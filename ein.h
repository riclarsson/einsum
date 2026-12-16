#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <ranges>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ein {
namespace detail {
namespace stdr = std::ranges;

//! A string literal as a template argument: an index string such as "ij".
template <std::size_t N> struct str_ {
  consteval str_(const char (&in)[N]) { stdr::copy_n(in, N, str); }
  char str[N];

  //! The number of indices.
  static consteval std::size_t size() { return N - 1; }

  //! The index characters, without the trailing '\0'.
  consteval std::array<char, N - 1> to_array() const {
    std::array<char, N - 1> out{};
    stdr::copy_n(str, N - 1, out.begin());
    return out;
  }
};

//! Whether the index string cs is empty.
template <std::array cs> consteval bool empty_() { return cs.size() == 0; }

//! The position of index c in cs, or the largest std::size_t if absent.
template <char c, std::array cs> consteval std::size_t find_() {
  constexpr std::size_t N = cs.size();

  for (std::size_t i = 0; i < N; ++i) {
    if (cs[i] == c)
      return i;
  }

  return std::numeric_limits<std::size_t>::max();
}

//! The size of index c, from the first operand whose index string has it.
template <char c, std::array cf, std::array... cs>
constexpr std::size_t size_(const auto &xf, const auto &...xs) {
  constexpr std::size_t dim = find_<c, cf>();

  if constexpr (dim != std::numeric_limits<std::size_t>::max()) {
    if constexpr (requires {
                    { xf.extent(dim) } -> std::integral;
                  }) {
      return static_cast<std::size_t>(xf.extent(dim));
    } else if constexpr (requires {
                           { stdr::size(xf) } -> std::integral;
                         }) {
      return stdr::size(xf);
    } else {
      static_assert(false, "Cannot determine the size of an index: the first "
                           "operand that has it needs .extent() or a size");
    }
  } else if constexpr (sizeof...(cs) == 0) {
    return std::numeric_limits<std::size_t>::max();
  } else {
    return size_<c, cs...>(xs...);
  }
}

//! cs with the first occurrence of index c removed.
template <char c, std::array cs> consteval auto drop_() {
  constexpr std::size_t N = cs.size();

  std::array<char, N - 1> result{};
  bool done = false;
  for (std::size_t i = 0; i < N; ++i) {
    if (cs[i] == c and not done) {
      done = true;
    } else {
      result[i - done] = cs[i];
    }
  }

  return result;
}

//! How many times index c occurs in cs.
template <char c, std::array cs> consteval std::size_t count_() {
  constexpr std::size_t N = cs.size();
  std::size_t n = 0;

  for (std::size_t i = 0; i < N; ++i)
    n += cs[i] == c;

  return n;
}

//! cs with every occurrence of index c removed.
template <char c, std::array cs> consteval auto redrank_() {
  if constexpr (count_<c, cs>() == 0) {
    return cs;
  } else {
    return redrank_<c, drop_<c, cs>()>();
  }
}

//! N full_extent slices, which keep N dimensions whole in a submdspan.
template <std::size_t N> consteval std::array<std::full_extent_t, N> jokers_() {
  std::array<std::full_extent_t, N> out;
  out.fill(std::full_extent);
  return out;
}

//! The submdspan slices that fix dimension M of N to i, keeping the rest.
template <std::size_t M, std::size_t N, typename T>
[[nodiscard]] constexpr auto tup_(T &&i)
  requires(M < N)
{
  constexpr std::size_t l = M;
  constexpr std::size_t r = N - M - 1;

  static_assert(l < N, "Left must be less than N");
  static_assert(r < N, "Right must be less than N");

  constexpr bool has_left = l > 0;
  constexpr bool has_right = r > 0;

  if constexpr (has_left and has_right) {
    return std::tuple_cat(
        jokers_<l>(), std::forward_as_tuple(std::forward<T>(i)), jokers_<r>());
  } else if constexpr (has_left) {
    return std::tuple_cat(jokers_<l>(),
                          std::forward_as_tuple(std::forward<T>(i)));
  } else if constexpr (has_right) {
    return std::tuple_cat(std::forward_as_tuple(std::forward<T>(i)),
                          jokers_<r>());
  } else {
    static_assert(M == 0, "M must be 0");
    static_assert(N == 1, "N must be 1");
    return std::forward_as_tuple(std::forward<T>(i));
  }
}

//! The submdspan of s with dimension M of N fixed to i.
template <std::size_t M, std::size_t N, typename Self>
constexpr decltype(auto) sub_(Self &&s, std::size_t i)
  requires(M < N)
{
  return std::apply(
      [&s]<typename... AccT>(AccT &&...x) {
        return std::submdspan(s, std::forward<AccT>(x)...);
      },
      tup_<M, N>(i));
}

//! arr with the dimensions that have index c fixed to i (arr if none have).
template <char c, std::array cs, typename T>
constexpr decltype(auto) reddim_(T &&arr, std::size_t i [[maybe_unused]]) {
  constexpr std::size_t N = cs.size();
  constexpr std::size_t n = count_<c, cs>();

  if constexpr (n == 0 or N == 0) {
    return std::forward<T>(arr);
  } else if constexpr (n == 1) {
    if constexpr (N == 1) {
      // Index ranges by their own (signed) difference type: views take that
      // in operator[], and a std::size_t would be an implicit conversion.
      if constexpr (stdr::random_access_range<T>)
        return stdr::begin(arr)[static_cast<stdr::range_difference_t<T>>(i)];
      else
        return arr[i];
    } else {
      return sub_<find_<c, cs>(), N>(arr, i);
    }
  } else {
    return reddim_<c, drop_<c, cs>()>(sub_<find_<c, cs>(), N>(arr, i), i);
  }
}

//! The element type of an operand.
template <typename X> consteval auto elem_() {
  using U = std::remove_cvref_t<X>;
  if constexpr (requires { typename U::extents_type; })
    return std::type_identity<typename U::value_type>{};
  else if constexpr (stdr::range<U>)
    return std::type_identity<stdr::range_value_t<U>>{};
  else
    return std::type_identity<U>{};
}

//! Helper wrapping elem_() to get the type directly.
template <typename X> using elem_t = typename decltype(elem_<X>())::type;

//! The type products are computed and summed in.
template <typename T, typename... X> consteval auto acc_() {
  if constexpr (requires { typename std::common_type_t<T, elem_t<X>...>; })
    return std::type_identity<std::common_type_t<T, elem_t<X>...>>{};
  else
    return std::type_identity<T>{};
}

//! Helper wrapping acc_() to get the type directly.
template <typename T, typename... X>
using acc_t = typename decltype(acc_<T, X...>())::type;

//! Whether X is a std::mdspan.
template <typename X> constexpr bool is_mdspan_ = false;
template <typename T, typename E, typename L, typename A>
constexpr bool is_mdspan_<std::mdspan<T, E, L, A>> = true;

//! A std::mdspan of rank r.
template <typename X, std::size_t r>
concept mdspan_ =
    is_mdspan_<std::remove_cvref_t<X>> and std::remove_cvref_t<X>::rank() == r;

//! An operand for an index string of length r: a value that is not a range
//! for r == 0, a random-access range for r == 1, or an mdspan of rank r.
template <typename X, std::size_t r>
concept input_ =
    (r == 0 and not stdr::range<X> and
     not is_mdspan_<std::remove_cvref_t<X>>) or
    (r == 1 and stdr::random_access_range<X>) or (r > 0 and mdspan_<X, r>);

//! The type an element of an operand is assigned through.
template <typename X> consteval auto ref_() {
  using U = std::remove_cvref_t<X>;
  if constexpr (is_mdspan_<U>)
    return std::type_identity<typename U::reference>{};
  else if constexpr (stdr::range<X>)
    return std::type_identity<stdr::range_reference_t<X>>{};
  else
    return std::type_identity<X>{};
}

//! Helper wrapping ref_() to get the type directly.
template <typename X> using ref_t = typename decltype(ref_<X>())::type;

//! An input_ whose elements can be assigned.
template <typename X, std::size_t r>
concept output_ = input_<X, r> and std::is_assignable_v<ref_t<X>, elem_t<X>>;

//! Which end of an operand's index string is contiguous in memory.
enum class layout_ : char { right, left, unknown };

//! The layout_ of an operand.
template <typename T> consteval layout_ layout_of_() {
  using U = std::remove_cvref_t<T>;
  if constexpr (requires { typename U::layout_type; }) {
    if constexpr (std::same_as<typename U::layout_type, std::layout_right>)
      return layout_::right;
    else if constexpr (std::same_as<typename U::layout_type, std::layout_left>)
      return layout_::left;
    else
      return layout_::unknown;
  } else {
    return layout_::right; // ranges and scalars have rank 0 or 1
  }
}

//! The distinct indices of all operands in the order they are written: the
//! first `second` characters of `first`.
template <std::array... cs> consteval auto indices_() {
  std::array<char, (cs.size() + ... + 0)> idx{};
  std::size_t n = 0;
  auto collect = [&](const auto &s) {
    for (char ch : s)
      if (std::find(idx.begin(), idx.begin() + n, ch) == idx.begin() + n)
        idx[n++] = ch;
  };
  (collect(cs), ...);
  return std::pair{idx, n};
}

//! The order to loop over the indices, outermost first, given every operand's
//! index string (the output's first) and layout. The index that is the
//! contiguous dimension of the most operands goes innermost; ties go to the
//! index that is the next-to-contiguous dimension of more operands, and so on.
//! Remaining ties keep the written order, as does everything without layout
//! information.
template <std::array... cs>
consteval auto order_(std::array<layout_, sizeof...(cs)> lay) {
  constexpr auto all = indices_<cs...>();
  constexpr std::size_t K = all.second;
  constexpr std::size_t R = std::max({cs.size()..., std::size_t{1}});

  std::array<char, K> idx{};
  std::copy_n(all.first.begin(), K, idx.begin());

  // score[k][d]: in how many operands index k is the d-th fastest dimension.
  std::array<std::array<std::size_t, R>, K> score{};
  std::size_t op = 0;
  auto rate = [&](const auto &s) {
    const std::size_t r = s.size();
    for (std::size_t p = 0; p < r; ++p) {
      if (r > 1 and lay[op] == layout_::unknown)
        continue;
      const std::size_t d = r == 1                      ? 0
                            : lay[op] == layout_::right ? r - 1 - p
                                                        : p;
      const auto k = static_cast<std::size_t>(
          std::find(idx.begin(), idx.end(), s[p]) - idx.begin());
      ++score[k][d];
    }
    ++op;
  };
  (rate(cs), ...);

  // Stable insertion sort: more contiguous indices go last (innermost).
  std::array<std::size_t, K> perm{};
  for (std::size_t k = 0; k < K; ++k)
    perm[k] = k;
  for (std::size_t a = 1; a < K; ++a)
    for (std::size_t b = a; b > 0 and score[perm[b]] < score[perm[b - 1]]; --b)
      std::swap(perm[b], perm[b - 1]);

  std::array<char, K> out{};
  for (std::size_t k = 0; k < K; ++k)
    out[k] = idx[perm[k]];
  return out;
}

//! The order without its first (outermost) index.
template <std::array order> consteval auto pop_() {
  std::array<char, order.size() - 1> out{};
  std::copy(order.begin() + 1, order.end(), out.begin());
  return out;
}

//! Whether a summed index comes before an output index in the order: then
//! each output element is visited more than once and must be accumulated.
template <std::array order, std::array rs> consteval bool interleaved_() {
  bool summed_seen = false;
  for (char ch : order) {
    const bool is_out = std::find(rs.begin(), rs.end(), ch) != rs.end();
    if (is_out and summed_seen)
      return true;
    summed_seen = summed_seen or not is_out;
  }
  return false;
}

//! The order with the output's indices moved first, keeping relative order.
template <std::array order, std::array rs> consteval auto outputs_first_() {
  std::array<char, order.size()> out{};
  std::size_t n = 0;
  for (char ch : order)
    if (std::find(rs.begin(), rs.end(), ch) != rs.end())
      out[n++] = ch;
  for (char ch : order)
    if (std::find(rs.begin(), rs.end(), ch) == rs.end())
      out[n++] = ch;
  return out;
}

//! Only the output's indices of the order, keeping their relative order.
template <std::array order, std::array rs> consteval auto outputs_() {
  constexpr std::size_t n = [] {
    std::size_t k = 0;
    for (char ch : order)
      if (std::find(rs.begin(), rs.end(), ch) != rs.end())
        ++k;
    return k;
  }();
  std::array<char, n> out{};
  std::copy_n(outputs_first_<order, rs>().begin(), n, out.begin());
  return out;
}

//! Sum over the indices in `order` into a local, then the product of factors.
template <typename T, std::array order, std::array... cs>
constexpr T redsum_(const auto &...xs) {
  if constexpr (empty_<order>()) {
    // Small integers multiply and add as int: cast back explicitly.
    return static_cast<T>((... * static_cast<T>(xs)));
  } else {
    constexpr char c = order[0];
    const std::size_t n = size_<c, cs...>(xs...);

    T sum{};
    for (std::size_t i = 0; i < n; ++i)
      sum =
          static_cast<T>(sum + redsum_<T, pop_<order>(), redrank_<c, cs>()...>(
                                   reddim_<c, cs>(xs, i)...));
    return sum;
  }
}

//! A pattern as kernels see it: whether the output is added to, and the index
//! strings renamed and joined by ',' with the output first, as in "a,ab,b".
template <bool add, std::array pattern> struct pattern_ {};

//! The joined pattern and the order of the inputs that canonical_() keeps,
//! and the pattern as written, joined with its inputs in that order.
template <std::size_t N, std::size_t K> struct canonical_t {
  std::array<char, N> pattern{};
  std::array<std::size_t, K> perm{};
  std::array<char, N> written{};
};

//! Of every order of the inputs, find the one whose strings, with the indices
//! renamed by first appearance (output first) and joined by ',', sort first,
//! with perm[k] the position in the call of the k-th input in that order.
//! When several orders give that string, the first order wins.
//!
//! The order is built one input at a time. As ',' sorts before every index, an
//! input whose renamed string is the smallest at a step gives the smaller
//! joined string whatever follows, so only inputs that tie at a step are
//! tried. Of those, an input is skipped when an earlier one that ties is the
//! same string, or when the indices that each of the two adds are in no other
//! input left: taking the earlier one first then gives the same string.
template <std::array rs, std::array... cs> consteval auto canonical_() {
  constexpr std::size_t K = sizeof...(cs);
  constexpr std::size_t M = std::max({std::size_t{0}, cs.size()...});
  constexpr std::size_t N =
      rs.size() + (std::size_t{0} + ... + (1 + cs.size()));

  // The inputs padded to one length, so the k-th can be read in a loop.
  std::array<std::array<char, M>, K> in{};
  const std::array<std::size_t, K> size{cs.size()...};
  std::size_t k = 0;
  (stdr::copy(cs, in[k++].begin()), ...);

  // A partial order: the joined string s up to n, the index renamed to
  // 'a' + j in seen[j] for j < m, and the first t inputs in perm.
  struct step_t {
    std::array<char, N> s{}, seen{};
    std::array<std::size_t, K> perm{};
    std::array<bool, K> used{};
    std::size_t n = 0, m = 0, t = 0;

    constexpr void put(char c) {
      std::size_t j = 0;
      while (j < m and seen[j] != c)
        ++j;
      if (j == m)
        seen[m++] = c;
      s[n++] = static_cast<char>('a' + j);
    }

    constexpr std::string_view joined() const { return {s.data(), n}; }
  };

  // The partial order with input p added at the end.
  const auto then = [&](step_t x, std::size_t p) {
    x.s[x.n++] = ',';
    for (std::size_t i = 0; i < size[p]; ++i)
      x.put(in[p][i]);
    x.perm[x.t++] = p;
    x.used[p] = true;
    return x;
  };

  canonical_t<N, K> best{};
  bool found = false;
  const auto search = [&](this const auto &self, const step_t &x) -> void {
    if (found and x.joined() > std::string_view{best.pattern.data(), x.n})
      return;
    if (x.t == K) {
      if (not found or x.s < best.pattern)
        best = canonical_t<N, K>{x.s, x.perm};
      found = true;
      return;
    }

    std::array<step_t, K> next{};
    std::string_view least{};
    bool any = false;
    for (std::size_t p = 0; p < K; ++p) {
      if (x.used[p])
        continue;
      next[p] = then(x, p);
      if (not any or next[p].joined() < least)
        least = next[p].joined();
      any = true;
    }

    const auto ties = [&](std::size_t p) {
      return not x.used[p] and next[p].joined() == least;
    };
    const auto text = [&](std::size_t p) {
      return std::string_view{in[p].data(), size[p]};
    };
    // Whether the indices that p adds are in no other input that is left.
    const auto alone = [&](std::size_t p) {
      const std::string_view seen{x.seen.data(), x.m};
      for (char c : text(p))
        for (std::size_t r = 0; r < K; ++r)
          if (r != p and not x.used[r] and not seen.contains(c) and
              text(r).contains(c))
            return false;
      return true;
    };
    for (std::size_t p = 0; p < K; ++p) {
      if (not ties(p))
        continue;
      bool same = false;
      for (std::size_t q = 0; q < p and not same; ++q)
        same = ties(q) and (text(q) == text(p) or (alone(q) and alone(p)));
      if (not same)
        self(next[p]);
    }
  };

  step_t start{};
  for (char c : rs)
    start.put(c);
  search(start);

  std::size_t n = 0;
  for (char c : rs)
    best.written[n++] = c;
  for (std::size_t p : best.perm) {
    best.written[n++] = ',';
    for (std::size_t i = 0; i < size[p]; ++i)
      best.written[n++] = in[p][i];
  }
  return best;
}

//! The canonical form of a pattern, for kernels to specialize on. type_t is
//! the same for every renaming of the indices and every order of the inputs,
//! so "i", "ij", "j" and "i", "k", "ik" share it, but a transpose such as
//! "i", "ji", "j" does not. A kernel takes the inputs in the canonical order:
//! its k-th input is input perm[k] of the call. The ein:: calls must write
//! their inputs in that order, so perm only reorders what is left of a
//! pattern once the loops have peeled some of its indices.
template <bool add, std::array rs, std::array... cs> struct kernel_help_ {
  static constexpr auto canonical = canonical_<rs, cs...>();
  using type_t = pattern_<add, canonical.pattern>;
  static constexpr std::array<std::size_t, sizeof...(cs)> perm = canonical.perm;

  //! The canonical form, as in "a,ab,b": the same for every pattern that
  //! shares the kernel.
  static constexpr std::string_view pattern() {
    return {canonical.pattern.data(), canonical.pattern.size()};
  }

  //! The pattern as written, joined by ',' with the inputs in the order the
  //! kernel takes them: "i,ij,j" for "i", "j", "ij", so operator() gets the
  //! output, beta, the "ij" input and then the "j" input. This is also the
  //! order that the compiler asks for when an ein:: call is not canonical.
  static constexpr std::string_view order() {
    return {canonical.written.data(), canonical.written.size()};
  }

  //! Whether the inputs are written in canonical order.
  static constexpr bool is_canonical = [] {
    for (std::size_t k = 0; k < perm.size(); ++k)
      if (perm[k] != k)
        return false;
    return true;
  }();

  //! What to write instead when the inputs are not in canonical order.
  static constexpr auto message_ = [] {
    constexpr std::string_view head = "ein: the inputs of ",
                               tail = " are not in canonical order; write "
                                      "them as ";
    constexpr std::size_t N = canonical.written.size();
    std::array<char, head.size() + N + tail.size() + N> out{};
    auto it = stdr::copy(head, out.begin()).out;
    it = stdr::copy(rs, it).out;
    ((*it++ = ',', it = stdr::copy(cs, it).out), ...);
    it = stdr::copy(tail, it).out;
    stdr::copy(canonical.written, it);
    return out;
  }();
  static constexpr std::string_view message() {
    return {message_.data(), message_.size()};
  }

  //! What to say when the kernel for this pattern cannot take the operands.
  static constexpr auto call_message_ = [] {
    constexpr std::string_view yes = "ein: sum_kernel<kernel_help<true, \"";
    constexpr std::string_view no = "ein: sum_kernel<kernel_help<false, \"";
    constexpr std::string_view head = add ? yes : no;
    constexpr std::string_view comma = "\", \"";
    constexpr std::string_view tail = "\">::type_t> has value true but cannot "
                                      "be called as operator()(out, beta, "
                                      "in...) with these operands";
    constexpr std::size_t N = canonical.written.size();
    constexpr std::size_t grow = (comma.size() - 1) * sizeof...(cs);
    std::array<char, head.size() + N + grow + tail.size()> out{};
    auto it = stdr::copy(head, out.begin()).out;
    for (char c : canonical.written) {
      if (c == ',')
        it = stdr::copy(comma, it).out;
      else
        *it++ = c;
    }
    stdr::copy(tail, it);
    return out;
  }();
  static constexpr std::string_view call_message() {
    return {call_message_.data(), call_message_.size()};
  }
};

//! Fails to compile, with a message that says how to write the pattern,
//! unless the inputs of rs, cs... are written in canonical order.
template <std::array rs, std::array... cs> consteval void in_order_() {
  using help = kernel_help_<false, rs, cs...>;
  static_assert(help::is_canonical, help::message());
}

//! kernel_help_ for a pattern written in canonical order.
template <bool add, std::array rs, std::array... cs>
struct kernel_help_in_order_ : kernel_help_<add, rs, cs...> {
  static_assert(kernel_help_<add, rs, cs...>::is_canonical,
                kernel_help_<add, rs, cs...>::message());
};

//! kernel_help_ from string literals, which must be written in canonical
//! order: kernel_help<true, "i", "ij", "j">.
template <bool add, str_ rs, str_... cs>
using kernel_help = kernel_help_in_order_<add, rs.to_array(), cs.to_array()...>;
} // namespace detail

//! A fast path for one pattern, such as a BLAS call: specialize it for a
//! detail::kernel_help<...>::type_t with value set to true and an operator(),
//! which is then called in place of the loops. value is read directly, so a
//! specialization without it fails to compile. This default has no fast path.
template <typename Pattern> struct sum_kernel {
  static constexpr bool value = false;
};

namespace detail {

//! The scale of the output when there is none: ein::sum and ein::add.
struct one_ {};

//! Call the sum_kernel of the pattern in help with the output, its scale as
//! an A (0 to overwrite, 1 to add, or the scale b) and the inputs in the
//! kernel's order. Fails to compile, saying which kernel, when its operator()
//! cannot take them.
template <typename help, typename A, bool add>
void kernel_(auto &&xr, const auto &b, const auto &...xs) {
  using kernel = sum_kernel<typename help::type_t>;

  A beta{};
  if constexpr (add and std::same_as<std::remove_cvref_t<decltype(b)>, one_>)
    beta = static_cast<A>(1);
  else if constexpr (add)
    beta = static_cast<A>(b);

  const auto in = std::tie(xs...);
  [&]<std::size_t... k>(std::index_sequence<k...>) {
    constexpr bool callable =
        requires { kernel{}(xr, beta, std::get<help::perm[k]>(in)...); };
    static_assert(callable, help::call_message());
    if constexpr (callable)
      kernel{}(xr, beta, std::get<help::perm[k]>(in)...);
  }(std::make_index_sequence<sizeof...(xs)>{});
}

//! Loop over the indices in `order` until the output is fully indexed, then
//! sum the remaining (summed) indices with redsum_. With add, the result is
//! added to the output, scaled by b first unless b is one_, instead of
//! overwriting it.
template <typename A, bool add, std::array order, std::array rs,
          std::array... cs>
constexpr void sum_(auto &&xr, const auto &b, const auto &...xs) {
  /*! NOTE:
   * Here is a place to add optimizations
   * for specific cases, such as copy, matmul, etc.
   * For instance, any "i", "ij", "j" pattern is a
   * matrix-vector multiplication.
   *
   * So if an optimization is implemented, patterns
   * like "mi", "mij", "mj" would end up making use of it.
   */

  // A sum_kernel for what is left of the pattern does the rest at runtime,
  // even when no output index is left, as for a dot product.
  using help = kernel_help_<add, rs, cs...>;
  if constexpr (sum_kernel<typename help::type_t>::value) {
    if !consteval {
      kernel_<help, A, add>(xr, b, xs...);
      return;
    }
  }

  if constexpr (empty_<rs>()) {
    using T = std::remove_cvref_t<decltype(xr)>;
    if constexpr (not add)
      xr = static_cast<T>(redsum_<A, order, cs...>(xs...));
    else if constexpr (std::same_as<std::remove_cvref_t<decltype(b)>, one_>)
      xr = static_cast<T>(static_cast<A>(xr) + redsum_<A, order, cs...>(xs...));
    else
      xr = static_cast<T>(static_cast<A>(b) * static_cast<A>(xr) +
                          redsum_<A, order, cs...>(xs...));
  } else {
    constexpr char c = order[0];
    const std::size_t n = size_<c, rs, cs...>(xr, xs...);

    for (std::size_t i = 0; i < n; i++)
      sum_<A, add, pop_<order>(), redrank_<c, rs>(), redrank_<c, cs>()...>(
          reddim_<c, rs>(xr, i), b, reddim_<c, cs>(xs, i)...);
  }
}

//! Set every element of the output that has the indices `rs` to zero.
template <std::array rs> constexpr void zero_(auto &&xr) {
  if constexpr (empty_<rs>()) {
    xr = std::remove_cvref_t<decltype(xr)>{};
  } else {
    constexpr char c = rs[0];
    const std::size_t n = size_<c, rs>(xr);
    for (std::size_t i = 0; i < n; i++)
      zero_<redrank_<c, rs>()>(reddim_<c, rs>(xr, i));
  }
}

//! Multiply every element of the output that has the indices `rs` by b.
template <std::array rs> constexpr void scale_(auto &&xr, const auto &b) {
  if constexpr (empty_<rs>()) {
    using T = std::remove_cvref_t<decltype(xr)>;
    xr = static_cast<T>(static_cast<T>(b) * xr);
  } else {
    constexpr char c = rs[0];
    const std::size_t n = size_<c, rs>(xr);
    for (std::size_t i = 0; i < n; i++)
      scale_<redrank_<c, rs>()>(reddim_<c, rs>(xr, i), b);
  }
}

//! Choose the loop order from the operands' layouts and run the loops.
//! b scales the output in an add; it is one_ when there is no scale.
template <bool add, std::array rs, std::array... cs>
constexpr void run_(auto &&xr, const auto &b, const auto &...xs) {
  constexpr auto order = order_<rs, cs...>(
      {layout_of_<decltype(xr)>(), layout_of_<decltype(xs)>()...});

  using T = elem_t<decltype(xr)>;
  using B = std::remove_cvref_t<decltype(b)>;
  constexpr bool scaled = not std::same_as<B, one_>;
  // A scale is a factor like the inputs, so its type joins the common type.
  using A = std::conditional_t<scaled, acc_t<T, B, decltype(xs)...>,
                               acc_t<T, decltype(xs)...>>;

  // A sum_kernel for the whole pattern takes it as the call gave it, before
  // the output is zeroed or scaled below.
  using help = kernel_help_<add, rs, cs...>;
  if constexpr (sum_kernel<typename help::type_t>::value) {
    if !consteval {
      kernel_<help, A, add>(xr, b, xs...);
      return;
    }
  }

  if constexpr (not interleaved_<order, rs>()) {
    sum_<A, add, order, rs, cs...>(xr, b, xs...);
  } else if constexpr (std::same_as<A, T>) {
    if constexpr (not add)
      zero_<rs>(xr);
    else if constexpr (scaled)
      scale_<rs>(xr, b);
    sum_<A, true, order, rs, cs...>(xr, one_{}, xs...);
  } else {
    // Summing in the output would narrow every term: sum in A instead.
    sum_<A, add, outputs_first_<order, rs>(), rs, cs...>(xr, b, xs...);
  }
}

//! Every index of the pattern rs, cs..., once each, in the order written.
template <std::array rs, std::array... cs> consteval auto all_() {
  constexpr auto all = indices_<rs, cs...>();
  std::array<char, all.second> out{};
  std::copy_n(all.first.begin(), all.second, out.begin());
  return out;
}

//! Whether a sum_kernel takes the pattern rs, cs... itself or once some of
//! the indices in todo are peeled off it, as the loops of sum_ peel them:
//! each index in todo is either peeled or kept. Once no output index is left,
//! the loops sum the rest without looking for a kernel.
template <bool add, std::array todo, std::array rs, std::array... cs>
consteval bool reaches_() {
  if constexpr (sum_kernel<
                    typename kernel_help_<add, rs, cs...>::type_t>::value) {
    return true;
  } else if constexpr (empty_<rs>() or empty_<todo>()) {
    return false;
  } else {
    constexpr char c = todo[0];
    return reaches_<add, pop_<todo>(), rs, cs...>() or
           reaches_<add, pop_<todo>(), redrank_<c, rs>(),
                    redrank_<c, cs>()...>();
  }
}

//! Send to put, one character at a time, what to say when the function of
//! ein::tra<rs, cs...> cannot be called with what is left of the inputs.
template <std::array rs, std::array... cs>
constexpr void tra_message_(auto put) {
  const auto text = [&](std::string_view s) {
    for (char c : s)
      put(c);
  };
  const auto fixed = [](char c) {
    return std::find(rs.begin(), rs.end(), c) != rs.end();
  };

  text("ein: the function of tra<\"");
  text({rs.data(), rs.size()});
  ((text("\", \""), text({cs.data(), cs.size()})), ...);
  text("\"> cannot be called as f(");
  bool first = true;
  const auto left = [&](const auto &s) {
    if (not first)
      text(", ");
    first = false;
    put('"');
    for (char c : s)
      if (not fixed(c))
        put(c);
    put('"');
  };
  (left(cs), ...);

  // The output's indices, each once, in the order written.
  std::array<char, rs.size()> out{};
  std::size_t m = 0;
  for (char c : rs)
    if (std::find(out.begin(), out.begin() + m, c) == out.begin() + m)
      out[m++] = c;
  if (m == 0) {
    text("): the whole inputs");
    return;
  }
  text("): what is left of each input once ");
  for (std::size_t k = 0; k < m; ++k) {
    if (k > 0)
      text(", ");
    put(out[k]);
  }
  text(m == 1 ? " is fixed" : " are fixed");
}

//! The message of tra_message_ for ein::tra<rs, cs...>, kept from the call
//! for the innermost loop, where f is called.
template <std::array rs, std::array... cs> struct tra_help_ {
  static constexpr std::size_t length = [] {
    std::size_t n = 0;
    tra_message_<rs, cs...>([&](char) { ++n; });
    return n;
  }();
  static constexpr auto message_ = [] {
    std::array<char, length> out{};
    std::size_t n = 0;
    tra_message_<rs, cs...>([&](char c) { out[n++] = c; });
    return out;
  }();
  static constexpr std::string_view message() {
    return {message_.data(), message_.size()};
  }
};

//! Loop over the output's indices in `order` and store f of what is left of
//! the inputs. Fails to compile, with the message of help, when f cannot be
//! called with them.
template <typename help, std::array order, std::array rs, std::array... cs,
          class Transform>
constexpr void tra_(auto &&xr, Transform &f, const auto &...xs) {
  if constexpr (empty_<rs>()) {
    constexpr bool callable = requires { f(xs...); };
    static_assert(callable, help::message());
    if constexpr (callable)
      xr = static_cast<std::remove_cvref_t<decltype(xr)>>(f(xs...));
  } else {
    constexpr char c = order[0];
    const std::size_t n = size_<c, rs>(xr);

    for (std::size_t i = 0; i < n; i++)
      tra_<help, pop_<order>(), redrank_<c, rs>(), redrank_<c, cs>()...>(
          reddim_<c, rs>(xr, i), f, reddim_<c, cs>(xs, i)...);
  }
}
} // namespace detail

//! Store in xr the product of the inputs, summed over indices xr lacks.
//! The inputs must be written in canonical order (see kernel_help_), or the
//! call fails to compile with a message that says how to write them.
template <detail::str_ sr, detail::str_... si>
constexpr void sum(auto &&xr, const auto &...xi)
  requires(sizeof...(si) == sizeof...(xi) and
           detail::output_<decltype(xr), sr.size()> and
           (detail::input_<decltype(xi), si.size()> and ...))
{
  detail::in_order_<sr.to_array(), si.to_array()...>();
  detail::run_<false, sr.to_array(), si.to_array()...>(
      std::forward<decltype(xr)>(xr), detail::one_{}, xi...);
}

//! As ein::sum with an empty output string, but returns the result as a T:
//! auto x = ein::sum<double, "i", "i">(a, b);
template <typename T, detail::str_... si>
constexpr T sum(const auto &...xi)
  requires(sizeof...(si) == sizeof...(xi) and
           (detail::input_<decltype(xi), si.size()> and ...))
{
  detail::in_order_<std::array<char, 0>{}, si.to_array()...>();
  T x{};
  detail::run_<false, std::array<char, 0>{}, si.to_array()...>(
      x, detail::one_{}, xi...);
  return x;
}

//! As ein::sum, but adds the result to the output: out += in1 * in2 * ...
template <detail::str_ sr, detail::str_... si>
constexpr void add(auto &&xr, const auto &...xi)
  requires(sizeof...(si) == sizeof...(xi) and
           detail::output_<decltype(xr), sr.size()> and
           (detail::input_<decltype(xi), si.size()> and ...))
{
  detail::in_order_<sr.to_array(), si.to_array()...>();
  detail::run_<true, sr.to_array(), si.to_array()...>(
      std::forward<decltype(xr)>(xr), detail::one_{}, xi...);
}

//! As ein::add, but scales the output by b first: out = b * out + in1 * ...
//! The scale is a value, so ein::add<"i", "ij", "j">(y, b, C, x) is
//! y = b * y + C * x, while ein::add<"i", "", "ij", "j">(y, a, C, x) is
//! y += a * C * x: the "" is all that tells them apart.
template <detail::str_ sr, detail::str_... si>
constexpr void add(auto &&xr, const auto &b, const auto &...xi)
  requires(sizeof...(si) == sizeof...(xi) and
           detail::output_<decltype(xr), sr.size()> and
           detail::input_<decltype(b), 0> and
           (detail::input_<decltype(xi), si.size()> and ...))
{
  detail::in_order_<sr.to_array(), si.to_array()...>();
  detail::run_<true, sr.to_array(), si.to_array()...>(
      std::forward<decltype(xr)>(xr), b, xi...);
}

//! Whether a sum_kernel takes the pattern sr, si..., or what is left of it
//! once the loops have peeled some set of its indices, with add as in
//! kernel_help: static_assert(ein::uses_kernel<false, "mi", "mij", "mj">()).
//! Which indices the loops peel first follows the operands' layouts. Below
//! the whole pattern, ein::sum adds (add true) to an output it has zeroed
//! when the loop order puts a summed index outside an output index.
template <bool add, detail::str_ sr, detail::str_... si>
consteval bool uses_kernel() {
  detail::in_order_<sr.to_array(), si.to_array()...>();
  return detail::reaches_<add, detail::all_<sr.to_array(), si.to_array()...>(),
                          sr.to_array(), si.to_array()...>();
}

//! Store in each element of xr the result of f on what is left of the inputs.
//! The loops run over the output's indices in the order ein::sum would choose
//! from the layouts, and the inputs must be written in canonical order, as
//! for ein::sum, so f takes them in that order.
template <detail::str_ sr, detail::str_... si, class Transform>
constexpr void tra(auto &&xr, Transform f, const auto &...xi)
  requires(sizeof...(si) == sizeof...(xi) and
           detail::output_<decltype(xr), sr.size()> and
           (detail::input_<decltype(xi), si.size()> and ...))
{
  detail::in_order_<sr.to_array(), si.to_array()...>();
  constexpr auto order = detail::order_<sr.to_array(), si.to_array()...>(
      {detail::layout_of_<decltype(xr)>(),
       detail::layout_of_<decltype(xi)>()...});
  detail::tra_<detail::tra_help_<sr.to_array(), si.to_array()...>,
               detail::outputs_<order, sr.to_array()>(), sr.to_array(),
               si.to_array()...>(std::forward<decltype(xr)>(xr), f, xi...);
}

} // namespace ein
