#pragma once

#include <cstddef>

namespace frsr::roaring::detail {

// `condition ? if_true : if_false`, kept a conditional move where the compiler is told how to: in a loop it would
// otherwise turn it into a branch on the probe, which a search's compare, going either way at random, mispredicts.
template <typename T>
[[ nodiscard, gnu::always_inline ]] inline T select_unpredictable( bool const condition, T const if_true, T const if_false ) noexcept {
#if defined( __GNUC__ ) && !defined( __clang__ )
    return __builtin_expect_with_probability( condition, 1, 0.5 ) ? if_true : if_false;
#elif defined( __has_builtin ) && __has_builtin( __builtin_unpredictable )
    return __builtin_unpredictable( condition ) ? if_true : if_false;
#else
    return condition ? if_true : if_false;
#endif
}

// The first index in (lo, lo + len] whose key is not below a bound, `below( lo )` holding and `below( lo + len )` not
// (or lo + len being the end). The window halves a fixed number of times, so only `lo` depends on the keys read: one
// compare and one conditional move from each load to the next.
// [croaring-ref] deps/croaring/src/array_util.c:croaring_gallop_uint16
template <typename Below>
[[ nodiscard, gnu::always_inline ]] inline std::size_t first_not_below_in_window( std::size_t lo, std::size_t len, Below const below ) noexcept {
    while ( len > 1 ) {
        auto const half{ len >> 1U };
        lo = select_unpredictable( below( lo + half ), lo + half, lo );
        len -= half;
    }
    return lo + 1;
}

} // namespace frsr::roaring::detail
