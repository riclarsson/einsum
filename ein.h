#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <ranges>
#include <stdexcept>
#include <string>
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

  static consteval std::size_t size() { return N - 1; }

  consteval std::array<char, N - 1> to_array() const {
    std::array<char, N - 1> out{};
    stdr::copy_n(str, N - 1, out.begin());
    return out;
  }
};

template <std::array cs> consteval bool empty_() { return cs.size() == 0; }

//! The position of index c in cs, or the largest std::size_t if absent.
template <char c, std::array cs> consteval std::size_t find_() {
  constexpr std::size_t N = cs.size();

  for (std::size_t i = 0; i < N; ++i) {
    if (cs[i] == c) return i;
  }

  return std::numeric_limits<std::size_t>::max();
}

//! The size of index c, from the first operand whose index string has it.
template <char c, std::array cf, std::array... cs> constexpr std::size_t size_(const auto &xf, const auto &...xs) {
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
      static_assert(false,
                    "Cannot determine the size of an index: the first "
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
  bool                    done = false;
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
  std::size_t           n = 0;

  for (std::size_t i = 0; i < N; ++i) n += cs[i] == c;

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

template <std::size_t N> consteval std::array<std::full_extent_t, N> jokers_() {
  std::array<std::full_extent_t, N> out;
  out.fill(std::full_extent);
  return out;
}

//! The submdspan slices that fix dimension M of N to i, keeping the rest.
template <std::size_t M, std::size_t N, typename T> [[nodiscard]] constexpr auto tup_(T &&i) requires(M < N) {
  constexpr std::size_t l = M;
  constexpr std::size_t r = N - M - 1;

  static_assert(l < N, "Left must be less than N");
  static_assert(r < N, "Right must be less than N");

  constexpr bool has_left  = l > 0;
  constexpr bool has_right = r > 0;

  if constexpr (has_left and has_right) {
    return std::tuple_cat(jokers_<l>(), std::forward_as_tuple(std::forward<T>(i)), jokers_<r>());
  } else if constexpr (has_left) {
    return std::tuple_cat(jokers_<l>(), std::forward_as_tuple(std::forward<T>(i)));
  } else if constexpr (has_right) {
    return std::tuple_cat(std::forward_as_tuple(std::forward<T>(i)), jokers_<r>());
  } else {
    static_assert(M == 0, "M must be 0");
    static_assert(N == 1, "N must be 1");
    return std::forward_as_tuple(std::forward<T>(i));
  }
}

//! The submdspan of s with dimension M of N fixed to i.
template <std::size_t M, std::size_t N, typename Self> constexpr decltype(auto) sub_(Self &&s, std::size_t i)
    requires(M < N) {
  return std::apply([&s]<typename... AccT>(AccT &&...x) { return std::submdspan(s, std::forward<AccT>(x)...); },
                    tup_<M, N>(i));
}

//! arr with the dimensions that have index c fixed to i (arr if none have).
template <char c, std::array cs, typename T> constexpr decltype(auto) reddim_(T &&arr, std::size_t i [[maybe_unused]]) {
  constexpr std::size_t N = cs.size();
  constexpr std::size_t n = count_<c, cs>();

  if constexpr (n == 0 or N == 0) {
    return std::forward<T>(arr);
  } else if constexpr (n == 1) {
    if constexpr (N == 1) {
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

template <typename X> consteval auto elem_() {
  using U = std::remove_cvref_t<X>;
  if constexpr (requires { typename U::extents_type; })
    return std::type_identity<typename U::value_type>{};
  else if constexpr (stdr::range<U>)
    return std::type_identity<stdr::range_value_t<U>>{};
  else
    return std::type_identity<U>{};
}

//! The element type of an operand.
template <typename X> using elem_t = typename decltype(elem_<X>())::type;

template <typename T, typename... X> consteval auto acc_() {
  if constexpr (requires { typename std::common_type_t<T, elem_t<X>...>; })
    return std::type_identity<std::common_type_t<T, elem_t<X>...>>{};
  else
    return std::type_identity<T>{};
}

//! The type products are computed and summed in.
template <typename T, typename... X> using acc_t = typename decltype(acc_<T, X...>())::type;

template <typename X> constexpr bool                                     is_mdspan_                          = false;
template <typename T, typename E, typename L, typename A> constexpr bool is_mdspan_<std::mdspan<T, E, L, A>> = true;

//! A std::mdspan of rank r.
template <typename X, std::size_t r>
concept mdspan_ = is_mdspan_<std::remove_cvref_t<X>> and std::remove_cvref_t<X>::rank() == r;

//! An operand for r indices: a value, a range for one, or a rank-r mdspan.
template <typename X, std::size_t r>
concept input_ = (r == 0 and not stdr::range<X> and not is_mdspan_<std::remove_cvref_t<X>>) or
                 (r == 1 and stdr::random_access_range<X>) or (r > 0 and mdspan_<X, r>);

template <typename X> consteval auto ref_() {
  using U = std::remove_cvref_t<X>;
  if constexpr (is_mdspan_<U>)
    return std::type_identity<typename U::reference>{};
  else if constexpr (stdr::range<X>)
    return std::type_identity<stdr::range_reference_t<X>>{};
  else
    return std::type_identity<X>{};
}

//! The type an element of an operand is assigned through.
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
    return layout_::right;
  }
}

//! The distinct indices of all operands in written order, and their count.
template <std::array... cs> consteval auto indices_() {
  std::array<char, (cs.size() + ... + 0)> idx{};
  std::size_t                             n       = 0;
  auto                                    collect = [&](const auto &s) {
    for (char ch : s)
      if (std::find(idx.begin(), idx.begin() + n, ch) == idx.begin() + n) idx[n++] = ch;
  };
  (collect(cs), ...);
  return std::pair{idx, n};
}

//! The loop order from the layouts, the most contiguous index innermost.
template <std::array... cs> consteval auto order_(std::array<layout_, sizeof...(cs)> lay) {
  constexpr auto        all = indices_<cs...>();
  constexpr std::size_t K   = all.second;
  constexpr std::size_t R   = std::max({cs.size()..., std::size_t{1}});

  std::array<char, K> idx{};
  std::copy_n(all.first.begin(), K, idx.begin());

  std::array<std::array<std::size_t, R>, K> score{};
  std::size_t                               op   = 0;
  auto                                      rate = [&](const auto &s) {
    const std::size_t r = s.size();
    for (std::size_t p = 0; p < r; ++p) {
      if (r > 1 and lay[op] == layout_::unknown) continue;
      const std::size_t d = r == 1 ? 0 : lay[op] == layout_::right ? r - 1 - p : p;
      const auto        k = static_cast<std::size_t>(std::find(idx.begin(), idx.end(), s[p]) - idx.begin());
      ++score[k][d];
    }
    ++op;
  };
  (rate(cs), ...);

  std::array<std::size_t, K> perm{};
  for (std::size_t k = 0; k < K; ++k) perm[k] = k;
  for (std::size_t a = 1; a < K; ++a)
    for (std::size_t b = a; b > 0 and score[perm[b]] < score[perm[b - 1]]; --b) std::swap(perm[b], perm[b - 1]);

  std::array<char, K> out{};
  for (std::size_t k = 0; k < K; ++k) out[k] = idx[perm[k]];
  return out;
}

//! The order without its first (outermost) index.
template <std::array order> consteval auto pop_() {
  std::array<char, order.size() - 1> out{};
  std::copy(order.begin() + 1, order.end(), out.begin());
  return out;
}

//! Whether a summed index comes before an output index in the order.
template <std::array order, std::array rs> consteval bool interleaved_() {
  bool summed_seen = false;
  for (char ch : order) {
    const bool is_out = std::find(rs.begin(), rs.end(), ch) != rs.end();
    if (is_out and summed_seen) return true;
    summed_seen = summed_seen or not is_out;
  }
  return false;
}

//! The order with the output's indices moved first, keeping relative order.
template <std::array order, std::array rs> consteval auto outputs_first_() {
  std::array<char, order.size()> out{};
  std::size_t                    n = 0;
  for (char ch : order)
    if (std::find(rs.begin(), rs.end(), ch) != rs.end()) out[n++] = ch;
  for (char ch : order)
    if (std::find(rs.begin(), rs.end(), ch) == rs.end()) out[n++] = ch;
  return out;
}

//! Only the output's indices of the order, keeping their relative order.
template <std::array order, std::array rs> consteval auto outputs_() {
  constexpr std::size_t n = [] {
    std::size_t k = 0;
    for (char ch : order)
      if (std::find(rs.begin(), rs.end(), ch) != rs.end()) ++k;
    return k;
  }();
  std::array<char, n> out{};
  std::copy_n(outputs_first_<order, rs>().begin(), n, out.begin());
  return out;
}

//! Sum over the indices in `order` into a local, then the product of factors.
template <typename T, std::array order, std::array... cs> constexpr T redsum_(const auto &...xs) {
  if constexpr (empty_<order>()) {
    return static_cast<T>((... * static_cast<T>(xs)));
  } else {
    constexpr char    c = order[0];
    const std::size_t n = size_<c, cs...>(xs...);

    T sum{};
    for (std::size_t i = 0; i < n; ++i)
      sum = static_cast<T>(sum + redsum_<T, pop_<order>(), redrank_<c, cs>()...>(reddim_<c, cs>(xs, i)...));
    return sum;
  }
}

//! The canonical form, its order of the inputs, and the pattern in it.
template <std::size_t N, std::size_t K> struct canonical_t {
  std::array<char, N>        pattern{};
  std::array<std::size_t, K> perm{};
  std::array<char, N>        written{};
};

//! The canonical form of a pattern, built greedily one input at a time.
template <std::size_t R, std::size_t... C>
consteval auto canonical_(const std::array<char, R> &rs, const std::array<char, C> &...cs) {
  constexpr std::size_t K = sizeof...(cs);
  constexpr std::size_t M = std::max({std::size_t{0}, C...});
  constexpr std::size_t N = R + (std::size_t{0} + ... + (1 + C));

  std::array<std::array<char, M>, K> in{};
  const std::array<std::size_t, K>   size{C...};
  std::size_t                        k = 0;
  (stdr::copy(cs, in[k++].begin()), ...);

  //! A partial order: its joined string, renamed indices and inputs so far.
  struct step_t {
    std::array<char, N>        s{}, seen{};
    std::array<std::size_t, K> perm{};
    std::array<bool, K>        used{};
    std::size_t                n = 0, m = 0, t = 0;

    //! Append index c, renamed by first appearance.
    constexpr void put(char c) {
      std::size_t j = 0;
      while (j < m and seen[j] != c) ++j;
      if (j == m) seen[m++] = c;
      s[n++] = static_cast<char>('a' + j);
    }

    //! The joined string so far.
    constexpr std::string_view joined() const { return {s.data(), n}; }
  };

  const auto then = [&](step_t x, std::size_t p) {
    x.s[x.n++] = ',';
    for (std::size_t i = 0; i < size[p]; ++i) x.put(in[p][i]);
    x.perm[x.t++] = p;
    x.used[p]     = true;
    return x;
  };

  canonical_t<N, K> best{};
  bool              found  = false;
  const auto        search = [&](this const auto &self, const step_t &x) -> void {
    if (found and x.joined() > std::string_view{best.pattern.data(), x.n}) return;
    if (x.t == K) {
      if (not found or x.s < best.pattern) best = canonical_t<N, K>{x.s, x.perm};
      found = true;
      return;
    }

    std::array<step_t, K> next{};
    std::string_view      least{};
    bool                  any = false;
    for (std::size_t p = 0; p < K; ++p) {
      if (x.used[p]) continue;
      next[p] = then(x, p);
      if (not any or next[p].joined() < least) least = next[p].joined();
      any = true;
    }

    const auto ties  = [&](std::size_t p) { return not x.used[p] and next[p].joined() == least; };
    const auto text  = [&](std::size_t p) { return std::string_view{in[p].data(), size[p]}; };
    const auto alone = [&](std::size_t p) {
      const std::string_view seen{x.seen.data(), x.m};
      for (char c : text(p))
        for (std::size_t r = 0; r < K; ++r)
          if (r != p and not x.used[r] and not seen.contains(c) and text(r).contains(c)) return false;
      return true;
    };
    for (std::size_t p = 0; p < K; ++p) {
      if (not ties(p)) continue;
      bool same = false;
      for (std::size_t q = 0; q < p and not same; ++q)
        same = ties(q) and (text(q) == text(p) or (alone(q) and alone(p)));
      if (not same) self(next[p]);
    }
  };

  step_t start{};
  for (char c : rs) start.put(c);
  search(start);

  std::size_t n = 0;
  for (char c : rs) best.written[n++] = c;
  for (std::size_t p : best.perm) {
    best.written[n++] = ',';
    for (std::size_t i = 0; i < size[p]; ++i) best.written[n++] = in[p][i];
  }
  return best;
}

//! What to write instead when the inputs are not in canonical order.
template <std::size_t N, std::size_t R, std::size_t... C>
consteval auto order_message_(const std::array<char, N> &written,
                              const std::array<char, R> &rs,
                              const std::array<char, C> &...cs) {
  constexpr std::string_view                          head = "ein: the inputs of ";
  constexpr std::string_view                          tail = " are not in canonical order; write them as ";
  std::array<char, head.size() + N + tail.size() + N> out{};
  auto                                                it = stdr::copy(head, out.begin()).out;
  it                                                     = stdr::copy(rs, it).out;
  ((*it++ = ',', it = stdr::copy(cs, it).out), ...);
  it = stdr::copy(tail, it).out;
  stdr::copy(written, it);
  return out;
}

//! Not constexpr: calling it fails a constant evaluation without exceptions.
inline void inputs_not_in_canonical_order_() {}

//! A pattern as kernels see it: add, and its renamed, joined index strings.
template <std::size_t N> struct pattern_ {
  bool                add{};
  std::array<char, N> form{};

  //! The pattern {add, out, in...}, which must be written in canonical order.
  template <std::size_t R, std::size_t... C> consteval pattern_(bool a, const char (&rs)[R], const char (&...cs)[C])
      : add{a} {
    const auto c = canonical_(str_<R>{rs}.to_array(), str_<C>{cs}.to_array()...);
    form         = c.pattern;
    for (std::size_t k = 0; k < sizeof...(C); ++k) {
      if (c.perm[k] == k) continue;
#if defined(__cpp_exceptions)
      const auto message = order_message_(c.written, str_<R>{rs}.to_array(), str_<C>{cs}.to_array()...);
      throw std::logic_error(std::string(message.data(), message.size()));
#else
      inputs_not_in_canonical_order_();
#endif
    }
  }

  //! The pattern from add and its canonical form.
  consteval pattern_(bool a, const std::array<char, N> &s) : add{a}, form{s} {}
};

//! The size of the canonical form of {add, out, in...}.
template <std::size_t R, std::size_t... C> pattern_(bool, const char (&rs)[R], const char (&...cs)[C])
    -> pattern_<R - 1 + (std::size_t{0} + ... + C)>;

//! The canonical form of a pattern, as in "a,ab,b".
template <std::size_t N> constexpr std::string_view form_(const pattern_<N> &p) { return {p.form.data(), N}; }

//! "ein: sum_kernel<{add, "out", "in", ...}>", then tail.
template <bool add, std::size_t K, std::size_t N, std::size_t T>
consteval auto kernel_message_(const std::array<char, N> &written, const char (&tail)[T]) {
  constexpr std::string_view                                                        yes  = "ein: sum_kernel<{true, \"";
  constexpr std::string_view                                                        no   = "ein: sum_kernel<{false, \"";
  constexpr std::string_view                                                        head = add ? yes : no;
  constexpr std::string_view                                                        comma = "\", \"";
  constexpr std::string_view                                                        close = "\"}>";
  std::array<char, head.size() + N + (comma.size() - 1) * K + close.size() + T - 1> out{};
  auto it = stdr::copy(head, out.begin()).out;
  for (char c : written) {
    if (c == ',')
      it = stdr::copy(comma, it).out;
    else
      *it++ = c;
  }
  it = stdr::copy(close, it).out;
  stdr::copy_n(tail, T - 1, it);
  return out;
}

//! The canonical form of a pattern and its messages, for kernels and checks.
template <bool add, std::array rs, std::array... cs> struct kernel_help_ {
  static constexpr auto                                   canonical = canonical_(rs, cs...);
  static constexpr pattern_<canonical.pattern.size()>     key{add, canonical.pattern};
  static constexpr std::array<std::size_t, sizeof...(cs)> perm = canonical.perm;

  //! The pattern as written, with the inputs in the order kernels take them.
  static constexpr std::string_view order() { return {canonical.written.data(), canonical.written.size()}; }

  static constexpr auto call_message_ = kernel_message_<add, sizeof...(cs)>(
      canonical.written, " has value true but cannot be called as operator()(out, beta, in...) with these operands");

  //! What to say when the kernel for this pattern cannot take the operands.
  static constexpr std::string_view call_message() { return {call_message_.data(), call_message_.size()}; }

  static constexpr auto static_message_ =
      kernel_message_<add, sizeof...(cs)>(canonical.written, " has value true but its operator() is not static");

  //! What to say when the kernel's operator() is not static.
  static constexpr std::string_view static_message() { return {static_message_.data(), static_message_.size()}; }
};

}  // namespace detail

//! A fast path: specialize with value true and a static operator().
template <detail::pattern_ P> struct sum_kernel {
  static constexpr bool value = false;
};

//! A sum_kernel from Impl, whose operator() takes the inputs as written here.
template <class Impl, bool add, detail::str_ rs, detail::str_... cs> struct reorder_kernel {
  using help                         = detail::kernel_help_<add, rs.to_array(), cs.to_array()...>;
  static constexpr bool value        = true;
  static constexpr auto reorder_key_ = help::key;
  static constexpr auto from         = [] {
    std::array<std::size_t, sizeof...(cs)> out{};
    for (std::size_t j = 0; j < out.size(); ++j) out[help::perm[j]] = j;
    return out;
  }();

  //! Call Impl with the inputs in, given in canonical order, in the order written.
  template <std::size_t... k> static void call_(std::index_sequence<k...>, auto &&out, const auto &beta, const auto &in)
      requires requires { std::declval<Impl &>()(out, beta, std::get<from[k]>(in)...); } {
    constexpr bool is_static = requires { Impl::operator()(out, beta, std::get<from[k]>(in)...); };
    static_assert(is_static, "ein: the operator() of the Impl of ein::reorder_kernel is not static");
    if constexpr (is_static) Impl::operator()(out, beta, std::get<from[k]>(in)...);
  }

  //! The kernel: the inputs come in canonical order and go to Impl as written.
  static void operator()(auto &&out, const auto &beta, const auto &...in)
      requires requires { call_(std::index_sequence_for<decltype(in)...>{}, out, beta, std::tie(in...)); } {
    call_(std::index_sequence_for<decltype(in)...>{}, out, beta, std::tie(in...));
  }
};

namespace detail {

//! The scale of the output when there is none: ein::sum and ein::add.
struct one_ {};

//! Call the sum_kernel of help with the output, its scale and the inputs.
template <typename help, typename A, bool add> void kernel_(auto &&xr, const auto &b, const auto &...xs) {
  using kernel = sum_kernel<help::key>;

  A beta{};
  if constexpr (add and std::same_as<std::remove_cvref_t<decltype(b)>, one_>)
    beta = static_cast<A>(1);
  else if constexpr (add)
    beta = static_cast<A>(b);

  constexpr bool own = [] {
    if constexpr (requires { kernel::reorder_key_; })
      return std::same_as<sum_kernel<kernel::reorder_key_>, kernel>;
    else
      return true;
  }();
  static_assert(own, "ein: the pattern of ein::reorder_kernel is not that of the sum_kernel it is a base of");

  const auto in = std::tie(xs...);
  [&]<std::size_t... k>(std::index_sequence<k...>) {
    constexpr bool is_static = requires { kernel::operator()(xr, beta, std::get<help::perm[k]>(in)...); };
    constexpr bool callable  = requires { std::declval<kernel &>()(xr, beta, std::get<help::perm[k]>(in)...); };
    if constexpr (own) {
      static_assert(callable, help::call_message());
      static_assert(is_static or not callable, help::static_message());
      if constexpr (is_static) kernel::operator()(xr, beta, std::get<help::perm[k]>(in)...);
    }
  }(std::make_index_sequence<sizeof...(xs)>{});
}

//! Loop over `order` until the output is indexed, then sum the rest.
template <typename A, bool add, std::array order, std::array rs, std::array... cs>
constexpr void sum_(auto &&xr, const auto &b, const auto &...xs) {
  using help = kernel_help_<add, rs, cs...>;
  if constexpr (sum_kernel<help::key>::value) {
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
      xr = static_cast<T>(static_cast<A>(b) * static_cast<A>(xr) + redsum_<A, order, cs...>(xs...));
  } else {
    constexpr char    c = order[0];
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
    constexpr char    c = rs[0];
    const std::size_t n = size_<c, rs>(xr);
    for (std::size_t i = 0; i < n; i++) zero_<redrank_<c, rs>()>(reddim_<c, rs>(xr, i));
  }
}

//! Multiply every element of the output that has the indices `rs` by b.
template <std::array rs> constexpr void scale_(auto &&xr, const auto &b) {
  if constexpr (empty_<rs>()) {
    using T = std::remove_cvref_t<decltype(xr)>;
    xr      = static_cast<T>(static_cast<T>(b) * xr);
  } else {
    constexpr char    c = rs[0];
    const std::size_t n = size_<c, rs>(xr);
    for (std::size_t i = 0; i < n; i++) scale_<redrank_<c, rs>()>(reddim_<c, rs>(xr, i), b);
  }
}

//! Choose the loop order from the layouts and run a kernel or the loops.
template <bool add, std::array rs, std::array... cs> constexpr void run_(auto &&xr, const auto &b, const auto &...xs) {
  constexpr auto order = order_<rs, cs...>({layout_of_<decltype(xr)>(), layout_of_<decltype(xs)>()...});

  using T               = elem_t<decltype(xr)>;
  using B               = std::remove_cvref_t<decltype(b)>;
  constexpr bool scaled = not std::same_as<B, one_>;
  using A               = std::conditional_t<scaled, acc_t<T, B, decltype(xs)...>, acc_t<T, decltype(xs)...>>;

  using help = kernel_help_<add, rs, cs...>;
  if constexpr (sum_kernel<help::key>::value) {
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
    sum_<A, add, outputs_first_<order, rs>(), rs, cs...>(xr, b, xs...);
  }
}

//! Every index of the pattern rs, cs..., once each, in the order written.
template <std::array rs, std::array... cs> consteval auto all_() {
  constexpr auto               all = indices_<rs, cs...>();
  std::array<char, all.second> out{};
  std::copy_n(all.first.begin(), all.second, out.begin());
  return out;
}

//! Whether a sum_kernel takes the pattern once some of todo are peeled off.
template <bool add, std::array todo, std::array rs, std::array... cs> consteval bool reaches_() {
  if constexpr (sum_kernel<kernel_help_<add, rs, cs...>::key>::value) {
    return true;
  } else if constexpr (empty_<rs>() or empty_<todo>()) {
    return false;
  } else {
    constexpr char c = todo[0];
    return reaches_<add, pop_<todo>(), rs, cs...>() or
           reaches_<add, pop_<todo>(), redrank_<c, rs>(), redrank_<c, cs>()...>();
  }
}

//! Write by put the message for a function that ein::tra cannot call.
template <std::array rs, std::array... cs> constexpr void tra_message_(auto put) {
  const auto text = [&](std::string_view s) {
    for (char c : s) put(c);
  };
  const auto fixed = [](char c) { return std::find(rs.begin(), rs.end(), c) != rs.end(); };

  text("ein: the function of tra<\"");
  text({rs.data(), rs.size()});
  ((text("\", \""), text({cs.data(), cs.size()})), ...);
  text("\"> cannot be called as f(");
  bool       first = true;
  const auto left  = [&](const auto &s) {
    if (not first) text(", ");
    first = false;
    put('"');
    for (char c : s)
      if (not fixed(c)) put(c);
    put('"');
  };
  (left(cs), ...);

  std::array<char, rs.size()> out{};
  std::size_t                 m = 0;
  for (char c : rs)
    if (std::find(out.begin(), out.begin() + m, c) == out.begin() + m) out[m++] = c;
  if (m == 0) {
    text("): the whole inputs");
    return;
  }
  text("): what is left of each input once ");
  for (std::size_t k = 0; k < m; ++k) {
    if (k > 0) text(", ");
    put(out[k]);
  }
  text(m == 1 ? " is fixed" : " are fixed");
}

//! The tra_message_ of a call, kept for where its function is called.
template <std::array rs, std::array... cs> struct tra_help_ {
  static constexpr std::size_t length = [] {
    std::size_t n = 0;
    tra_message_<rs, cs...>([&](char) { ++n; });
    return n;
  }();
  static constexpr auto message_ = [] {
    std::array<char, length> out{};
    std::size_t              n = 0;
    tra_message_<rs, cs...>([&](char c) { out[n++] = c; });
    return out;
  }();

  //! The message, for static_assert.
  static constexpr std::string_view message() { return {message_.data(), message_.size()}; }
};

//! Loop over the output's indices in `order` and store f of what is left.
template <typename help, std::array order, std::array rs, std::array... cs, class Transform>
constexpr void tra_(auto &&xr, Transform &f, const auto &...xs) {
  if constexpr (empty_<rs>()) {
    constexpr bool callable = requires { f(xs...); };
    static_assert(callable, help::message());
    if constexpr (callable) xr = static_cast<std::remove_cvref_t<decltype(xr)>>(f(xs...));
  } else {
    constexpr char    c = order[0];
    const std::size_t n = size_<c, rs>(xr);

    for (std::size_t i = 0; i < n; i++)
      tra_<help, pop_<order>(), redrank_<c, rs>(), redrank_<c, cs>()...>(
          reddim_<c, rs>(xr, i), f, reddim_<c, cs>(xs, i)...);
  }
}
}  // namespace detail

//! Store in xr the product of the inputs, summed over indices xr lacks.
template <detail::str_ sr, detail::str_... si> constexpr void sum(auto &&xr, const auto &...xi)
    requires(sizeof...(si) == sizeof...(xi) and detail::output_<decltype(xr), sr.size()> and
             (detail::input_<decltype(xi), si.size()> and ...)) {
  detail::run_<false, sr.to_array(), si.to_array()...>(std::forward<decltype(xr)>(xr), detail::one_{}, xi...);
}

//! As ein::sum with an empty output string, but returns the result as a T.
template <typename T, detail::str_... si> constexpr T sum(const auto &...xi)
    requires(sizeof...(si) == sizeof...(xi) and (detail::input_<decltype(xi), si.size()> and ...)) {
  T x{};
  detail::run_<false, std::array<char, 0>{}, si.to_array()...>(x, detail::one_{}, xi...);
  return x;
}

//! As ein::sum, but adds the result to the output: out += in1 * in2 * ...
template <detail::str_ sr, detail::str_... si> constexpr void add(auto &&xr, const auto &...xi)
    requires(sizeof...(si) == sizeof...(xi) and detail::output_<decltype(xr), sr.size()> and
             (detail::input_<decltype(xi), si.size()> and ...)) {
  detail::run_<true, sr.to_array(), si.to_array()...>(std::forward<decltype(xr)>(xr), detail::one_{}, xi...);
}

//! As ein::add, but scales the output by b first: out = b * out + in1 * ...
template <detail::str_ sr, detail::str_... si> constexpr void add(auto &&xr, const auto &b, const auto &...xi)
    requires(sizeof...(si) == sizeof...(xi) and detail::output_<decltype(xr), sr.size()> and
             detail::input_<decltype(b), 0> and (detail::input_<decltype(xi), si.size()> and ...)) {
  detail::run_<true, sr.to_array(), si.to_array()...>(std::forward<decltype(xr)>(xr), b, xi...);
}

//! Whether a sum_kernel takes the pattern, or what the loops leave of it.
template <bool add, detail::str_ sr, detail::str_... si> consteval bool uses_kernel() {
  return detail::reaches_<add, detail::all_<sr.to_array(), si.to_array()...>(), sr.to_array(), si.to_array()...>();
}

//! Store in each element of xr the result of f on what is left of the inputs.
template <detail::str_ sr, detail::str_... si, class Transform>
constexpr void tra(auto &&xr, Transform f, const auto &...xi)
    requires(sizeof...(si) == sizeof...(xi) and detail::output_<decltype(xr), sr.size()> and
             (detail::input_<decltype(xi), si.size()> and ...)) {
  constexpr auto order = detail::order_<sr.to_array(), si.to_array()...>(
      {detail::layout_of_<decltype(xr)>(), detail::layout_of_<decltype(xi)>()...});
  detail::tra_<detail::tra_help_<sr.to_array(), si.to_array()...>,
               detail::outputs_<order, sr.to_array()>(),
               sr.to_array(),
               si.to_array()...>(std::forward<decltype(xr)>(xr), f, xi...);
}

}  // namespace ein
