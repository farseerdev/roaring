#pragma once

#include <algorithm>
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

// The first of `count` ascending entries (at least one), `stride` apart from `at` on, that is not below a bound, or the place after the
// last one: `below( entry )` holds for the entries before it and for none from it on. Each step cuts the entries that are left to a
// quarter with three compares that do not wait for each other, and nothing branches on a compare.
template <std::size_t stride = 1, typename Entry, typename Below>
[[ nodiscard, gnu::always_inline ]] inline Entry const * first_not_below( Entry const * at, std::size_t count, Below const below ) noexcept {
    while ( count > 3 ) {
        auto const quarter{ count / 4 };
        auto const step   { quarter * stride };
        auto const lower  { select_unpredictable( below( at +     step ), at +     step, at            ) };
        auto const upper  { select_unpredictable( below( at + 3 * step ), at + 3 * step, at + 2 * step ) };
        at = select_unpredictable( below( at + 2 * step ), upper, lower );
        count -= 3 * quarter;
    }
    if ( count == 1 ) { return at + std::size_t{ below( at ) } * stride; }
    // Two or three entries: `third` is 0 or 1. (A loop would end after a number of steps that differs from one container to the next,
    // which is hard to predict.)
    auto const last { count - 1 };
    auto const third{ last  / 2 };
    return at + ( std::size_t{ below( at ) } + std::size_t{ below( at + stride ) } + ( third & std::size_t{ below( at + last * stride ) } ) ) * stride;
}

// std::partition_point for a position expected near the front: probes at doubling distances from `first`
// and bisects only the span the last probe bracketed, so the cost follows the distance moved rather than
// the length of the range (a forward walk over a monotone sequence of queries then costs O(1) per step
// when the steps are short and O(log n) when they are long).
template <typename It, typename Pred>
[[nodiscard]] inline It gallop_partition_point( It first, It const last, Pred const pred ) noexcept {
    auto step{ std::ptrdiff_t{ 1 } };
    while ( first != last && pred( *first ) ) {
        ++first;
        auto const remaining{ last - first };
        if ( remaining <= step ) {
            return std::partition_point( first, last, pred );
        }
        if ( !pred( first[ step - 1 ] ) ) {
            return std::partition_point( first, first + step - 1, pred );
        }
        first += step;
        step  *= 2;
    }
    return first;
}

} // namespace frsr::roaring::detail
