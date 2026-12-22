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

// Makes `value` a value in a register as far as the compiler can tell, which it can no longer fold into the load it came
// from. Used where two loads feed a select: left alone, the compiler turns `c ? *a : *b` into one load of the selected
// address, which puts the load behind the compare that a search wants to have overlapped with it. It also stops the
// compiler from making vector code of the values.
template <typename T>
[[ gnu::always_inline ]] inline void keep_in_register( T & value ) noexcept {
#if defined( __GNUC__ ) || defined( __clang__ )
    __asm__( "" : "+r"( value ) );
#else
    static_cast<void>( value );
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
