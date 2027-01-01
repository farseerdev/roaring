#pragma once

#include <frsr/roaring/container_handle.hpp>
#include <frsr/roaring/container_layout.hpp>
#include <frsr/roaring/run_container.hpp>
#include <frsr/roaring/operations.hpp>
#include <frsr/roaring/run_selection_policy.hpp>
#include <frsr/roaring/tuning.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#ifndef FRSR_ROARING_HAS_PSI_VM
#   include <vector>
#else
#   include <psi/vm/containers/small_vector.hpp>
#endif

namespace frsr::roaring::detail {

#ifdef FRSR_ROARING_HAS_PSI_VM
// SBO-backed scratch storage mirroring the handle's inline capacity: value
// staging below array_sbo_size elements stays on the stack, larger scratch
// spills to the CRT heap.
template <typename T>
using small_array_values =
#if FRSR_ROARING_NO_SBO
    // Equal terms with the reference: no inline staging either.
    psi::vm::heap_vector<T, std::uint32_t>;
#else
    psi::vm::small_vector<T, array_sbo_size, std::uint32_t>;
#endif
#else
template <typename T>
using small_array_values = std::vector<T>;

template <typename T>
using heap_vector = std::vector<T>;
#endif

template <typename T>
inline void resize_uninitialized( small_array_values<T> & values, std::size_t const new_size ) {
#ifdef FRSR_ROARING_HAS_PSI_VM
    values.resize( static_cast<std::uint32_t>( new_size ), psi::vm::no_init );
#else
    values.resize( new_size );
#endif
}

#if defined( FRSR_ROARING_HAS_PSI_VM ) && !FRSR_ROARING_NO_SBO
// Distinct type from small_array_values only under psi::vm; without it both are
// std::vector and the overload above already covers it. Under FRSR_ROARING_NO_SBO
// small_array_values IS heap_vector, so the overload above covers it there too and
// defining this one would redeclare the same function.
template <typename T>
inline void resize_uninitialized( heap_vector<T> & values, std::size_t const new_size ) {
    values.resize( static_cast<std::uint32_t>( new_size ), psi::vm::no_init );
}
#endif

template <typename Layout, typename E, typename CowPolicy>
inline void resize_uninitialized( payload_vector<Layout, E, CowPolicy> & values, std::size_t const new_size ) {
    values.resize_uninitialized( static_cast<std::uint32_t>( new_size ) );
}

template <typename Layout>
using run_container = ::frsr::roaring::run_container<typename Layout::key_type>;

// The concrete container handle replaced std::variant<array, run, bitset>;
// the old name is kept as an alias so downstream spellings still read.
template <typename Layout, typename CowPolicy = cow_value_semantics>
using container_variant = container_handle<Layout, CowPolicy>;

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline std::size_t container_size( container_handle<Layout, CowPolicy> const & container ) {
    return container.cardinality();
}

// The array lookup (block search) is outlined, as the reference tail-calls array_container_contains: inlined,
// its loops give the dispatcher a stack frame and register saves that the bitset test (one word load and a
// bit test) would then pay as well.
template <typename Layout, typename CowPolicy>
[[nodiscard]] [[gnu::noinline]] bool array_container_contains(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const value
) noexcept {
    return container.as_array().contains( value );
}

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline bool container_contains(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const value
) noexcept {
    switch ( container.kind() ) {
        case container_kind::array : return array_container_contains( container, value );
        case container_kind::run   : return container.as_run().template contains<default_lookup_order>( value );
        case container_kind::bitset: return container.as_bitset().contains( value );
    }
    std::unreachable();
}

// The same for a caller that names the order of its lookups: only a run container is searched differently.
template <typename Layout, typename CowPolicy>
[[ nodiscard, gnu::always_inline ]] inline bool container_contains(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const value,
    lookup_order const order
) noexcept {
    if ( container.kind() != container_kind::run ) { return container_contains( container, value ); }
    auto const run_list{ container.as_run() };
    return order == lookup_order::random ? run_list.template contains<lookup_order::random>( value ) : run_list.template contains<lookup_order::ascending>( value );
}

// Whether a container holds a value, and the closed range of low keys around the value that have the same answer.
template <typename Low>
struct membership_range {
    Low  first;
    Low  last;
    bool present;
};

// container_contains() for an array or a run container, with the range: the run the value is in, or the gap between the
// two runs (or array values) next to it. A value an array holds is a range of its own. A bitset has no neighbours at hand.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline membership_range<typename Layout::low_type> container_membership_range(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const value
) noexcept {
    using low_type = typename Layout::low_type;
    low_type constexpr max{ Layout::low_mask };
    if ( container.kind() == container_kind::run ) {
        auto const runs{ container.as_run().runs };
        auto const count{ runs.size() };
        auto const next { runs_beginning_up_to( runs.data(), count, value ) };
        if ( next != 0 && value <= runs[ next - 1 ].end ) { return { runs[ next - 1 ].begin, runs[ next - 1 ].end, true }; }
        return {
            next == 0     ? low_type{ 0 } : static_cast<low_type>( runs[ next - 1 ].end + 1 ),
            next == count ? max           : static_cast<low_type>( runs[ next ].begin - 1 ),
            false
        };
    }
    assert( container.kind() == container_kind::array );
    auto const values{ container.as_array().values };
    auto const count { static_cast<std::uint32_t>( values.size() ) };
    auto const at    { sorted_array_lower_bound( values.data(), count, value ) };
    if ( at != count && values[ at ] == value ) { return { value, value, true }; }
    return {
        at == 0     ? low_type{ 0 } : static_cast<low_type>( values[ at - 1 ] + 1 ),
        at == count ? max           : static_cast<low_type>( values[ at ] - 1 ),
        false
    };
}

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline bool container_add(
    container_handle<Layout, CowPolicy> & container,
    typename Layout::low_type const value
) {
    switch ( container.kind() ) {
        case container_kind::array : return container.as_array ().add( value );
        case container_kind::run   : return container.as_run   ().add( value );
        case container_kind::bitset: return container.as_bitset().add( value );
    }
    std::unreachable();
}

// container_add() for a container the caller has already made private in this
// write sequence: the kind switch stays, the copy-on-write barrier does not run.
// See as_array_already_private() for the precondition - a bulk_context that has
// added to this very slot since it resolved it establishes it.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline bool container_add_already_private(
    container_handle<Layout, CowPolicy> & container,
    typename Layout::low_type const value
) {
    switch ( container.kind() ) {
        case container_kind::array : return as_array_already_private ( container ).add( value );
        case container_kind::run   : return as_run_already_private   ( container ).add( value );
        case container_kind::bitset: return as_bitset_already_private( container ).add( value );
    }
    std::unreachable();
}

// The group form of container_add(): the kind switch and the copy-on-write
// barrier behind the mutable view are paid once for the whole sorted group,
// where a value-at-a-time loop pays both per value. `sorted_values` must be
// sorted and duplicate-free - bitmap::add_many_sorted's grouping collapses
// repeats as it builds a group, which is where such input comes from (add_many
// sorts its input but does not unique it). Returns how many values were added.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline std::size_t container_add_sorted(
    container_handle<Layout, CowPolicy> & container,
    std::span<typename Layout::low_type const> const sorted_values
) {
    switch ( container.kind() ) {
        case container_kind::array : return container.as_array ().add_sorted( sorted_values );
        case container_kind::run   : return as_run_for_merge( container ).add_sorted( sorted_values );
        case container_kind::bitset: return container.as_bitset().add_sorted( sorted_values );
    }
    std::unreachable();
}

// The group form of container_add() for a batch that has not been reduced to low parts: a bitset sets the bits of
// `keys` as they come, every other kind asks `low_parts()` for the low parts with the duplicates dropped.
template <typename Layout, typename CowPolicy, typename LowParts>
[[nodiscard]] inline std::size_t container_add_sorted_keys(
    container_handle<Layout, CowPolicy> & container,
    std::span<typename Layout::key_type const> const keys,
    LowParts && low_parts
) {
    if ( container.kind() == container_kind::bitset ) {
        return container.as_bitset().add_sorted( keys );
    }
    return container_add_sorted( container, low_parts() );
}

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline bool container_remove(
    container_handle<Layout, CowPolicy> & container,
    typename Layout::low_type const value
) {
    switch ( container.kind() ) {
        case container_kind::array : return container.as_array ().remove( value );
        case container_kind::run   : return container.as_run   ().remove( value );
        case container_kind::bitset: return container.as_bitset().remove( value );
    }
    std::unreachable();
}

// The smallest and largest value of a container. A chunk never holds an empty container, so both exist; they are returned
// bare, because a value-or-nothing pair of this width is passed through the stack, where its parts are stored separately
// and read back whole.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline typename Layout::low_type container_first(
    container_handle<Layout, CowPolicy> const & container
) noexcept {
    return container.visit( []( auto const & current ) noexcept { return current.first(); } );
}

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline typename Layout::low_type container_last(
    container_handle<Layout, CowPolicy> const & container
) noexcept {
    return container.visit( []( auto const & current ) noexcept { return current.last(); } );
}

template <typename Layout, typename CowPolicy>
[[ nodiscard, gnu::always_inline ]] inline typename Layout::next_type container_next_after(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const value,
    std::uint32_t & position
) noexcept {
    return container.visit_inline( [ value, &position ]( auto const & current ) noexcept { return current.next_after( value, position ); } );
}

// f( value ) for every value of the container, in order, as the whole value of the container's chunk, until f returns
// false; whether every call returned true (CRoaring's container_iterate, which is given the chunk's first value as `base`
// and adds it to each value).
template <typename Layout, typename CowPolicy, typename F>
[[ nodiscard, gnu::always_inline ]] inline bool container_iterate( container_handle<Layout, CowPolicy> const & container, typename Layout::chunk_type const chunk, F && f ) {
    auto const base{ Layout::chunk_base( chunk ) };
    return container.visit_inline( [&]( auto const & current ) { return current.iterate( chunk, base, f ); } );
}

// f( value ) for every value of the container, in order, whatever f returns.
template <typename Layout, typename CowPolicy, typename F>
[[ gnu::always_inline ]] inline void container_for_each( container_handle<Layout, CowPolicy> const & container, typename Layout::chunk_type const chunk, F && f ) {
    std::ignore = container_iterate( container, chunk, [&]( typename Layout::key_type const value ) { f( value ); return true; } );
}

// f( first, last ) for every maximal stretch of consecutive set bits among the `count` words at `words`, in order, both ends
// included, as bit positions counted from the first word.
template <typename F>
[[ gnu::always_inline ]] inline void for_each_range_of_set_bits( std::uint64_t const * const words, std::size_t const count, F && f ) {
    constexpr auto all_ones{ ~std::uint64_t{ 0 } };
    // The word position is a 32-bit count: on AArch64 the loops that step over empty and full words are faster so
    // than with a 64-bit position.
    auto const last_word{ static_cast<std::uint32_t>( count - 1U ) };
    std::uint32_t word_index{ 0 };
    auto word{ words[ 0 ] };
    for ( ;; ) {
        while ( word == 0 && word_index < last_word ) {
            word = words[ ++word_index ];
        }
        if ( word == 0 ) {
            return;
        }
        auto const first{ word_index * 64U + static_cast<std::uint32_t>( std::countr_zero( word ) ) };
        // The bits below the range's start set too, so the range ends at the first clear bit of what follows.
        auto filled{ word | ( word - 1U ) };
        while ( filled == all_ones && word_index < last_word ) {
            filled = words[ ++word_index ];
        }
        if ( filled == all_ones ) {
            f( first, last_word * 64U + 63U );
            return;
        }
        f( first, word_index * 64U + static_cast<std::uint32_t>( std::countr_zero( ~filled ) ) - 1U );
        word = filled & ( filled + 1U );
    }
}

// f( first, last ) for ranges of consecutive values that together hold the container's values, in order, both ends
// included, as whole values of the container's chunk. A range may start right after the one before it: an array gives its
// values one by one, and a run container loaded from bytes may hold runs that touch.
template <typename Layout, typename CowPolicy, typename F>
[[ gnu::always_inline ]] inline void container_for_each_range( container_handle<Layout, CowPolicy> const & container, typename Layout::chunk_type const chunk, F && f ) {
    using key_type = typename Layout::key_type;
    auto const base{ Layout::chunk_base( chunk ) };
    switch ( container.kind() ) {
        case container_kind::array:
            for ( auto const value : container.as_array().values ) {
                f( static_cast<key_type>( base + value ), static_cast<key_type>( base + value ) );
            }
            return;
        case container_kind::run:
            for ( auto const & run : container.as_run().runs ) {
                f( static_cast<key_type>( base + run.begin ), static_cast<key_type>( base + run.end ) );
            }
            return;
        case container_kind::bitset:
            for_each_range_of_set_bits( container.as_bitset().words.begin(), Layout::word_count, [ & ]( std::uint32_t const first, std::uint32_t const last ) {
                f( static_cast<key_type>( base + first ), static_cast<key_type>( base + last ) );
            } );
            return;
    }
    std::unreachable();
}

// Gives the container's payload slack back to the allocator, returning the bytes
// freed. A bitset payload is exactly one word_count block, so it has no slack.
// [croaring-ref] deps/croaring/include/roaring/containers/containers.h:container_shrink_to_fit
template <typename Layout, typename CowPolicy>
inline std::size_t container_shrink_to_fit( container_handle<Layout, CowPolicy> & container ) {
    switch ( container.kind() ) {
        case container_kind::array : return container.template shrink_payload_to_fit<typename Layout::low_type>();
        case container_kind::run   : return container.template shrink_payload_to_fit<::frsr::roaring::run<typename Layout::low_type>>();
        case container_kind::bitset: return 0;
    }
    std::unreachable();
}

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline std::size_t container_byte_size( container_handle<Layout, CowPolicy> const & container ) noexcept {
    switch ( container.kind() ) {
        case container_kind::array : return container.count() * sizeof( typename Layout::low_type );
        case container_kind::run   : return container.count() * sizeof( ::frsr::roaring::run<typename Layout::low_type> );
        case container_kind::bitset: return Layout::word_count * sizeof( std::uint64_t );
    }
    std::unreachable();
}

// Extracts every value of an arbitrary container into a fresh sorted array
// handle (the array analog of the former array_from_bitset / array_from_run).
// (GCC is told to keep it a function of its own: optimize() flattens its calls, and the run fills below come out slower
// where they are inlined.)
template <typename Layout, typename CowPolicy = cow_value_semantics>
#if defined( __GNUC__ ) && !defined( __clang__ )
[[gnu::noinline]]
#endif
[[nodiscard]] inline container_handle<Layout, CowPolicy> array_handle_from_container( container_handle<Layout, CowPolicy> const & container ) {
    container_handle<Layout, CowPolicy> result;
    auto array{ result.as_array() };
    resize_uninitialized( array.values, container_size<Layout>( container ) );
    auto * out{ array.values.data() };
    if ( container.holds_run() ) {
        // A counted, index-addressed fill per run, which the compiler turns into vector stores. Runs that become an
        // array are mostly a few values long, and for those the vector loop is all set-up: a run of up to
        // short_run_block values is stored as one block of that many consecutive values, of which the next run
        // overwrites those past its end (a block that would reach past the array is stored value by value).
        // [croaring-ref] deps/croaring/src/containers/convert.c:array_container_from_run
        constexpr std::size_t shortest_vector_fill{ 16 };
        constexpr std::size_t short_run_block{ 4 };
        auto const * const out_end{ out + array.values.size() };
        for ( auto const & run : container.as_run().runs ) {
            auto const first{ run.begin };
            auto const count{ static_cast<std::size_t>( static_cast<typename Layout::low_type>( run.end - run.begin ) ) + 1U };
            if ( count <= short_run_block && static_cast<std::size_t>( out_end - out ) >= short_run_block ) {
                for ( std::size_t i{ 0 }; i < short_run_block; ++i ) { out[ i ] = static_cast<typename Layout::low_type>( first + i ); }
            } else if ( count < shortest_vector_fill ) {
#           if defined( __GNUC__ ) && !defined( __clang__ ) && __GNUC__ >= 14
#               pragma GCC novector
#           endif
                for ( std::size_t i{ 0 }; i < count; ++i ) { out[ i ] = static_cast<typename Layout::low_type>( first + i ); }
            } else {
                for ( std::size_t i{ 0 }; i < count; ++i ) { out[ i ] = static_cast<typename Layout::low_type>( first + i ); }
            }
            out += count;
        }
    } else {
        container_for_each<Layout>( container, typename Layout::chunk_type{}, [&]( typename Layout::key_type const value ) { *out++ = static_cast<typename Layout::low_type>( value ); } );
    }
    array.sync_header();
    return result;
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline heap_vector<typename Layout::low_type> sorted_values_from_container( container_handle<Layout, CowPolicy> const & container ) {
    heap_vector<typename Layout::low_type> result;
    result.reserve( static_cast<std::uint32_t>( container_size<Layout>( container ) ) );
    container_for_each<Layout>( container, typename Layout::chunk_type{}, [&]( typename Layout::key_type const value ) { result.push_back( static_cast<typename Layout::low_type>( value ) ); } );
    return result;
}

template <typename Layout>
[[nodiscard]] inline std::optional<run_container<Layout>> try_make_run_from_sorted_values_capped(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const byte_limit
);

// Counts maximal runs, stopping early once `cap` is reached (the count is then
// reported as exactly `cap`). Callers that only compare the run count against a
// threshold pass that threshold as the cap: on run-poor data — the common case,
// where the count grows by one per element — the scan then stops around the
// midpoint instead of walking the whole container. `cap` == npos counts exactly.
template <typename Layout>
[[nodiscard]] inline std::size_t run_count_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const cap = std::numeric_limits<std::size_t>::max()
) noexcept;

#if FRSR_ROARING_X86_V4
// The run starts of `n` words, eight words a step: a word's starts are its bits whose lower neighbour is clear, the
// neighbour of its lowest bit being the top bit of the word before, which is loaded from one word back. The sum is
// compared against `cap` every 64 words.
FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t run_count_from_words_v4( std::uint64_t const * const words, std::size_t const n, std::size_t const cap ) noexcept {
    if ( n == 0 ) {
        return 0;
    }
    auto run_count{ static_cast<std::size_t>( std::popcount( words[ 0 ] & ~( words[ 0 ] << 1U ) ) ) };
    std::size_t i{ 1 };
    while ( i + 8 <= n && run_count < cap ) {
        auto const block_end{ i + std::min<std::size_t>( ( n - i ) / 8, 8 ) * 8 };
        auto sum{ _mm512_setzero_si512() };
        for ( ; i < block_end; i += 8 ) {
            auto const word    { _mm512_loadu_si512( words + i ) };
            auto const previous{ _mm512_loadu_si512( words + i - 1 ) };
            auto const starts  { _mm512_andnot_si512( _mm512_or_si512( _mm512_slli_epi64( word, 1 ), _mm512_srli_epi64( previous, 63 ) ), word ) };
            sum = _mm512_add_epi64( sum, _mm512_popcnt_epi64( starts ) );
        }
        run_count += static_cast<std::size_t>( _mm512_reduce_add_epi64( sum ) );
    }
    for ( ; i < n && run_count < cap; ++i ) {
        run_count += static_cast<std::size_t>( std::popcount( words[ i ] & ~( ( words[ i ] << 1U ) | ( words[ i - 1 ] >> 63U ) ) ) );
    }
    return std::min( run_count, cap );
}
#endif

// Counts maximal runs directly from a bitset's words — a run starts at every set
// bit whose predecessor (across the word boundary too) is clear — so the form
// decision for a bitset container needs no value materialization at all. Same
// early-exit contract as the sorted-values twin: the count saturates at `cap`.
template <typename Layout>
[[nodiscard]] inline std::size_t run_count_from_bitset_words(
    std::span<std::uint64_t const> const words,
    std::size_t const cap = std::numeric_limits<std::size_t>::max()
) noexcept;

// Builds a bitset handle by scattering the given sorted values.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> bitset_handle_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    container_handle<Layout, CowPolicy> && reuse = {}
);

// Builds a bitset handle holding the union of two non-empty arrays by scattering both straight into the
// words and counting the words once both are in: no merged intermediate. The caller owns the decision
// that the union is worth a bitset (its size bound is at or above the array limit) and demotes the result to an
// array when the count lands below it.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_array_container_union
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> bitset_handle_from_array_union(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    container_handle<Layout, CowPolicy> && reuse = {}
);

// Wraps a standalone run_container (the run kernels' result-builder type) into
// a run handle. Cardinality is taken as tracked by the kernel; endpoints come
// from the first/last run.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> handle_from_run_container( run_container<Layout> const & run ) {
    auto result{ container_handle<Layout, CowPolicy>::make_run() };
    auto ref{ result.as_run() };
    ref.runs.assign( { run.runs.data(), run.runs.size() } );
    result.set_cardinality( static_cast<std::uint32_t>( run.cardinality ) );
    if ( !run.runs.empty() ) {
        result.set_endpoints( run.runs.front().begin, run.runs.back().end );
    }
    return result;
}

// A run handle holding the whole low domain as its one run. Out of line: a walk seldom needs it, and g++ lifts the setup of its
// view out of the loop of the walk it is inlined into, where every call of the walk pays for that.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ nodiscard, gnu::noinline ]] inline container_handle<Layout, CowPolicy> full_run_handle() {
    using low_type = typename Layout::low_type;
    auto result{ container_handle<Layout, CowPolicy>::make_run() };
    auto ref{ result.as_run() };
    ::frsr::roaring::run<low_type> const whole{ low_type{ 0 }, std::numeric_limits<low_type>::max() };
    ref.runs.assign( { &whole, 1 } );
    result.set_cardinality( static_cast<std::uint32_t>( Layout::low_domain_size ) );
    result.set_endpoints( whole.begin, whole.end );
    return result;
}

// Exact CRoaring container_is_full: true only when the header still knows the
// container is saturated. A bitset whose count is stale answers from the count it holds, which is never
// above the true one (see mark_cardinality_stale), so it says full only when it is, and says no
// even if every bit happens to be set. Forced inline: it is a handful of header
// tests that GCC otherwise leaves as a call inside the many-way union walk.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard, gnu::always_inline]] inline bool container_is_known_full(
    container_handle<Layout, CowPolicy> const & handle
) noexcept;

// A run handle holding `sorted_values` (distinct, non-empty), which form exactly `run_count` maximal runs: the runs
// are written straight into a payload of their final size.
// [croaring-ref] deps/croaring/src/containers/convert.c:convert_run_optimize
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> run_handle_from_counted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const run_count
);

// RunSelectionPolicy gates whether the run-encoding branch is even considered:
// under run_selection_lazy this degrades to the CRoaring-parity array/bitset-only
// decision (see run_selection_policy.hpp). Defaults to run_selection_eager so
// every EXISTING caller of this function (direct or via the unparameterized
// bitmap<> instantiations) keeps today's behavior unless it opts into laziness.
// The array-vs-bitset-vs-run size heuristic shared by make_container_from_sorted_values
// (which copies the values into the chosen representation) and
// make_container_from_filled_array (which can keep an already-materialized array
// handle without a second allocation). Assumes sorted_values is non-empty.
//
// bitset_threshold is the cardinality from which the caller wants a bitset: the
// bitmap's default (array_to_bitset_threshold) sits, for 16-bit lows, one past the
// byte-parity point (a bitset is the smaller of the two from there on), so the
// default decision there is the pure smallest-form rule. A caller passing a LOWER threshold is
// asking for bitsets before they pay off in bytes — dense chunks whose consumers
// are intersection kernels (array∩bitset probes and word-parallel bitset∩bitset
// are far cheaper than merging two multi-thousand-element arrays) — so the
// threshold is honored as given rather than being re-gated on byte parity, which
// would silently reduce it to the default. A run still wins over the bitset when it
// is the smaller of the two (an explicit threshold trades against arrays only).
//
// The decision needs the values only for their run count, which `count_runs( cap )` supplies (from the values or
// from a bitset's words) and which is asked for only when runs are considered.
template <typename Layout, typename RunSelectionPolicy, typename CountRuns>
[[nodiscard]] inline container_kind choose_container_kind(
    std::size_t const cardinality,
    std::size_t const bitset_threshold,
    CountRuns && count_runs
);

// choose_container_kind for sorted values. `run_count` receives the count the choice was made with, which is exact
// whenever the choice is a run: that container is then built at its size.
template <typename Layout, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_kind choose_sorted_container_kind(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const bitset_threshold,
    std::size_t & run_count
);

template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_container_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const bitset_threshold
);

template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_container_from_sorted_vector(
    small_array_values<typename Layout::low_type> && sorted_values,
    std::size_t const bitset_threshold
);

// Companion to make_container_from_sorted_values for callers that have ALREADY
// materialized the sorted result into an owned array handle (e.g. the array∩bitset /
// array\bitset combine arms, which run filter_array_bitset_into straight into the
// result payload). The common array outcome returns that handle as-is — no second
// allocation, no scratch→payload copy, the whole point on the hot combine path —
// while the rare bitset/run outcomes rebuild from the handle's values exactly as
// make_container_from_sorted_values would.
template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_container_from_filled_array(
    container_handle<Layout, CowPolicy> && filled_array,
    std::size_t const bitset_threshold
) {
    auto const & const_handle{ filled_array };
    auto const view{ const_handle.as_array().values };
    if ( view.empty() ) {
        return container_handle<Layout, CowPolicy>{};
    }
    std::span<typename Layout::low_type const> const sorted_values{ view.data(), view.size() };
    std::size_t run_count{ 0 };
    switch ( choose_sorted_container_kind<Layout, RunSelectionPolicy>( sorted_values, bitset_threshold, run_count ) ) {
        case container_kind::bitset: return bitset_handle_from_sorted_values<Layout, CowPolicy>( sorted_values );
        case container_kind::run   : return run_handle_from_counted_values  <Layout, CowPolicy>( sorted_values, run_count );
        case container_kind::array : break;
    }
    return std::move( filled_array );
}

template <typename Layout>
using word_array = std::array<std::uint64_t, Layout::word_count>;

template <typename Layout, typename CowPolicy>
[[nodiscard]] inline word_array<Layout> words_from_container( container_handle<Layout, CowPolicy> const & container ) {
    if ( container.holds_bitset() ) {
        return container.as_bitset().words.as_array();
    }
    word_array<Layout> words{};
    container_for_each<Layout>( container, typename Layout::chunk_type{}, [&]( typename Layout::key_type const value ) {
        auto const word_index{ static_cast<std::size_t>( value ) >> 6U };
        auto const bit_index{ static_cast<unsigned>( value ) & 63U };
        words[ word_index ] |= std::uint64_t{ 1 } << bit_index;
    } );
    return words;
}

// A block of Count words stored whole: a constant size, which the compiler turns into a few vector stores.
template <std::size_t Count>
[[ gnu::always_inline ]] inline void store_whole_block( std::uint64_t * const words ) noexcept {
    std::memset( words, 0xFF, Count * sizeof( std::uint64_t ) );
}

// Stores `count` (at least one) words whole. Up to sixteen words are two blocks of a fixed size, one at the front and one
// at the end, which overlap when the count is not a whole number of blocks: no loop and no call. A call of memset costs
// more than the stores of a range that short (a run of a few hundred values is a range of 8 or 16 words), and a loop of
// word stores becomes that call again (clang does it to the reference's loop too). Blocks of thirty-two words measured
// slower than the call, so longer ranges keep it. The size classes are tried longest first: the ranges of 9 to 16 words
// are the ones met most.
[[ gnu::always_inline ]] inline void store_whole_words( std::uint64_t * const words, std::size_t const count ) noexcept {
    if ( count > 16U ) {
        std::memset( words, 0xFF, count * sizeof( std::uint64_t ) );
    } else if ( count > 8U ) {
        store_whole_block<8>( words ); store_whole_block<8>( words + count - 8U );
    } else if ( count > 4U ) {
        store_whole_block<4>( words ); store_whole_block<4>( words + count - 4U );
    } else if ( count > 2U ) {
        store_whole_block<2>( words ); store_whole_block<2>( words + count - 2U );
    } else {
        words[ 0 ]          = std::numeric_limits<std::uint64_t>::max();
        words[ count - 1U ] = std::numeric_limits<std::uint64_t>::max();
    }
}

// Sets the bits begin..end (inclusive): the end words take a partial mask and the words between are stored whole. A
// range inside one word is the short path: lists of many short runs are the ones whose ranges cost more than their
// stores.
// [croaring-ref] deps/croaring/include/roaring/bitset_util.h:bitset_set_lenrange
template <typename Layout>
[[ gnu::always_inline ]] inline void set_range_in_words(
    word_array<Layout> & words,
    typename Layout::low_type const begin,
    typename Layout::low_type const end
) noexcept {
    auto const first_word{ static_cast<std::size_t>( begin ) >> 6U };
    auto const last_word { static_cast<std::size_t>( end   ) >> 6U };
    auto const first_mask{ std::numeric_limits<std::uint64_t>::max() << ( begin & 63U ) };
    auto const last_mask { std::numeric_limits<std::uint64_t>::max() >> ( ~static_cast<unsigned>( end ) & 63U ) };
    if ( first_word == last_word ) [[ likely ]] {
        words[ first_word ] |= first_mask & last_mask;
        return;
    }
    if ( auto const whole{ last_word - first_word - 1U }; whole != 0 ) {
        store_whole_words( &words[ first_word + 1U ], whole );
    }
    words[ first_word ] |= first_mask;
    words[ last_word  ] |= last_mask;
}

// Sets the ranges of a list of runs, as the reference's loop over the runs of a run container does. One call a container,
// not one a range: a set of ranges is the part of a bigger function that does not belong in it (the stores, and the
// registers they need, were measured to change the rest of the function it was inlined into).
template <typename Layout>
[[ gnu::noinline ]] inline void set_runs_in_words(
    word_array<Layout> & words,
    std::span<::frsr::roaring::run<typename Layout::low_type> const> const runs
) noexcept {
    for ( auto const & current : runs ) {
        set_range_in_words<Layout>( words, current.begin, current.end );
    }
}

template <typename Layout>
inline void apply_range_to_words(
    word_array<Layout> & words,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    range_operation const op
) noexcept;

template <typename Layout>
[[nodiscard]] inline small_array_values<typename Layout::low_type> values_from_words( word_array<Layout> const & words ) {
    small_array_values<typename Layout::low_type> result;
    for ( std::size_t index{ 0 }; index < words.size(); ++index ) {
        auto word{ words[ index ] };
        while ( word != 0 ) {
            auto const bit{ static_cast<std::size_t>( std::countr_zero( word ) ) };
            result.push_back( static_cast<typename Layout::low_type>( ( index << 6U ) + bit ) );
            word &= word - 1U;
        }
    }
    return result;
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_bitset_container_from_words( word_array<Layout> const & words );

template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_container_from_words(
    word_array<Layout> const & words,
    std::size_t const bitset_threshold
);

template <typename Layout>
[[nodiscard]] inline word_array<Layout> combine_words(
    word_array<Layout> lhs,
    word_array<Layout> const & rhs,
    set_operation const op
) noexcept;

// ---- range flip ---------------------------------------------------------------
//
// The per-form negation over a closed range, as the reference's container_not_range
// does it: every form has a kernel that works on its own representation and decides
// its own result form, instead of expanding to words and re-deriving the form.

// The form decision's bitset arm: a result of this cardinality is held as a bitset.
template <typename Layout>
[[nodiscard]] constexpr bool is_bitset_cardinality( std::size_t const cardinality, std::size_t const bitset_threshold ) noexcept {
    return cardinality >= bitset_threshold && Layout::word_count * sizeof( std::uint64_t ) <= cardinality * sizeof( typename Layout::low_type );
}

// A new run [begin, end] appended after the n runs, merged into the last one when
// they touch. Returns the new run count.
template <typename Run>
[[nodiscard]] inline std::size_t append_run( Run * const runs, std::size_t const n, std::size_t const begin, std::size_t const end ) noexcept {
    using low_type = decltype( Run::begin );
    if ( n != 0 && static_cast<std::size_t>( runs[ n - 1 ].end ) + 1U == begin ) {
        runs[ n - 1 ].end = static_cast<low_type>( end );
        return n;
    }
    runs[ n ] = Run{ static_cast<low_type>( begin ), static_cast<low_type>( end ) };
    return n + 1U;
}

// Exclusive-or of the run [begin, end] into the runs built so far, where begin is
// not below the last run's begin (run_container_smart_append_exclusive).
template <typename Run>
[[nodiscard]] inline std::size_t append_run_exclusive( Run * const runs, std::size_t n, std::size_t const begin, std::size_t const end ) noexcept;

// Flip of [begin, end] in an array. A result past the bitset threshold with fewer
// runs than a bitset would take is built as runs straight from the values (the
// gaps inside the range, the values outside it): array_container_negation_range_to_any.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline container_handle<Layout, CowPolicy> flip_array_range(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    std::size_t const bitset_threshold
);

// The smallest form of a non-empty set held as `run_count` runs: the runs as they are, an array of the values, or
// a bitset. Sizes are the serialized ones: a run container is its two-byte run count plus four bytes per run, an
// array two bytes per value, a bitset its words (as in CRoaring's convert_run_to_efficient_container, runs keep
// a tie). The bitset is a candidate only from the threshold on. Every run result, flips and removals included,
// settles through this one rule.
template <typename Layout>
[[nodiscard]] constexpr container_kind choose_run_container_kind(
    std::size_t const cardinality,
    std::size_t const run_count,
    std::size_t const bitset_threshold
) noexcept {
    constexpr auto bitset_bytes{ Layout::word_count * sizeof( std::uint64_t ) };
    auto const array_bytes{ cardinality * sizeof( typename Layout::low_type ) };
    auto const run_bytes  { run_count * sizeof( ::frsr::roaring::run<typename Layout::low_type> ) + sizeof( typename Layout::low_type ) };
    auto const bitset_wins{ is_bitset_cardinality<Layout>( cardinality, bitset_threshold ) };
    if ( run_bytes <= array_bytes && !( bitset_wins && bitset_bytes < run_bytes ) ) {
        return container_kind::run;
    }
    return bitset_wins ? container_kind::bitset : container_kind::array;
}

// A standalone run container in the smallest of its three forms.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_container_from_runs(
    run_container<Layout> run,
    std::size_t const bitset_threshold
);

// A bitset handle holding the given runs (disjoint, ascending), which are set range by range into the zeroed words
// of the handle itself. The count is the sum of the run lengths.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard, gnu::noinline]] inline container_handle<Layout, CowPolicy> bitset_handle_from_runs( std::span<::frsr::roaring::run<typename Layout::low_type> const> const runs ) {
    if ( runs.empty() ) {
        return container_handle<Layout, CowPolicy>{};
    }
    auto result{ container_handle<Layout, CowPolicy>::make_bitset_zeroed() };
    auto bitset{ result.as_bitset() };
    auto & words{ bitset.words.as_array() };
    // The lengths are summed in a loop of their own, which is a vector sum, and the ranges set in another.
    auto cardinality{ static_cast<std::uint32_t>( runs.size() ) };
    for ( auto const & current : runs ) {
        cardinality += static_cast<std::uint32_t>( current.end - current.begin );
    }
    set_runs_in_words<Layout>( words, runs );
    result.set_cardinality( cardinality );
    result.set_endpoints( runs.front().begin, runs.back().end );
    return result;
}

// A run container (at least one run, header synced) in the smallest of its three forms: the runs as they are, an
// array of the values, or a bitset. `result` is moved from only when it is itself what is returned: a conversion
// whose allocation fails leaves it as it was, which lets a caller write `slot = settle_run_result( std::move( slot ) )`.
// The other functions that take a container by rvalue reference and return its new form keep the same rule.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline container_handle<Layout, CowPolicy> settle_run_result(
    container_handle<Layout, CowPolicy> && result,
    std::size_t const bitset_threshold
) {
    auto const runs{ std::as_const( result ).as_run().runs };
    switch ( choose_run_container_kind<Layout>( static_cast<std::size_t>( result.cardinality() ), runs.size(), bitset_threshold ) ) {
        case container_kind::run  : return result;
        case container_kind::array: return array_handle_from_container<Layout, CowPolicy>( result );
        case container_kind::bitset: break;
    }
    return bitset_handle_from_runs<Layout, CowPolicy>( { runs.data(), runs.size() } );
}

// Whether settle_run_result would hand a run container back as it is: asked on the handle where it lies, so that a
// pass over settled chunks moves none of them.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline bool run_is_settled( container_handle<Layout, CowPolicy> const & container, std::size_t const bitset_threshold ) noexcept {
    return container.holds_run() && container.cardinality() != 0 &&
        choose_run_container_kind<Layout>( static_cast<std::size_t>( container.cardinality() ), container.as_run().runs.size(), bitset_threshold ) == container_kind::run;
}

// Serialized size of `run_count` runs, as CRoaring counts it when it picks a container's form
// (run_container_serialized_size_in_bytes): the two-byte run count plus four bytes per run. An array is two bytes
// per value, a bitset its words.
template <typename Layout>
[[nodiscard]] constexpr std::size_t run_serialized_bytes( std::size_t const run_count ) noexcept {
    return run_count * sizeof( ::frsr::roaring::run<typename Layout::low_type> ) + sizeof( typename Layout::low_type );
}

// A run count from which runs serialize to more than `bytes`, the largest size they are compared with: a count
// capped here decides every comparison exactly as the true one would, so the counting may stop at it.
template <typename Layout>
[[nodiscard]] constexpr std::size_t run_count_cap( std::size_t const bytes ) noexcept {
    return bytes / sizeof( ::frsr::roaring::run<typename Layout::low_type> ) + 1U;
}

#if FRSR_ROARING_X86_V4
namespace x86_v4 {

#if FRSR_ROARING_ENABLE_RUNS_FROM_SORTED
// Writes the maximal runs of `size` sorted distinct 16-bit values (at least one) to `runs`, which holds exactly as
// many. A run ends at every value its successor does not follow by one: those pairs are found 32 at a compare, and
// VPCOMPRESSW packs the ends and the starts they name, which are stored interleaved (an end and the start of the
// next run lie side by side in the payload). No branch depends on where the runs end.
FRSR_ROARING_X86_V4_KERNEL
inline void runs_from_sorted_uint16(
    std::uint16_t const * const values, std::size_t const size, ::frsr::roaring::run<std::uint16_t> * const runs
) noexcept {
    static_assert( sizeof( ::frsr::roaring::run<std::uint16_t> ) == 2 * sizeof( std::uint16_t ) );
    alignas( 64 ) static constexpr std::uint16_t first_pairs[ 32 ]{
         0, 32,  1, 33,  2, 34,  3, 35,  4, 36,  5, 37,  6, 38,  7, 39,
         8, 40,  9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47
    };
    alignas( 64 ) static constexpr std::uint16_t last_pairs[ 32 ]{
        16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55,
        24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63
    };
    auto const one{ _mm512_set1_epi16( 1 ) };
    std::memcpy( runs, values, sizeof( std::uint16_t ) );
    // where the end of the run being written goes
    auto * out{ reinterpret_cast<unsigned char *>( runs ) + sizeof( std::uint16_t ) };
    for ( std::size_t i{ 0 }; i + 1 < size; i += 32 ) {
        auto const pairs { static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( std::min<std::size_t>( 32, size - 1 - i ) ) ) ) };
        auto const ahead { _mm512_maskz_loadu_epi16( pairs, values + i     ) };
        auto const behind{ _mm512_maskz_loadu_epi16( pairs, values + i + 1 ) };
        auto const breaks{ _mm512_mask_cmpneq_epi16_mask( pairs, behind, _mm512_add_epi16( ahead, one ) ) };
        auto const ends  { _mm512_maskz_compress_epi16( breaks, ahead  ) };
        auto const starts{ _mm512_maskz_compress_epi16( breaks, behind ) };
        auto const count { static_cast<unsigned>( std::popcount( static_cast<std::uint32_t>( breaks ) ) ) };
        _mm512_mask_storeu_epi16( out, static_cast<__mmask32>( _bzhi_u32( ~0U, 2 * count ) ), _mm512_permutex2var_epi16( ends, _mm512_load_si512( first_pairs ), starts ) );
        if ( count > 16 ) [[unlikely]] {
            _mm512_mask_storeu_epi16( out + 64, static_cast<__mmask32>( _bzhi_u32( ~0U, 2 * count - 32 ) ), _mm512_permutex2var_epi16( ends, _mm512_load_si512( last_pairs ), starts ) );
        }
        out += 2 * sizeof( std::uint16_t ) * count;
    }
    std::memcpy( out, values + size - 1, sizeof( std::uint16_t ) );
}
#endif // FRSR_ROARING_ENABLE_RUNS_FROM_SORTED

} // namespace x86_v4
#endif // FRSR_ROARING_X86_V4

// A run handle holding the set bits of `words` (`cardinality` of them, at least one), which form exactly
// `run_count` maximal runs: each run is found from its first set and its first clear bit, a word at a time.
// [croaring-ref] deps/croaring/src/containers/convert.c:convert_run_optimize
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> run_handle_from_counted_words(
    std::span<std::uint64_t const> const words,
    std::size_t const run_count,
    std::size_t const cardinality
);

// Explicit, caller-requested compaction (bitmap::optimize() and the finishes that settle containers in their
// smallest form), the decision of CRoaring's run_optimize (convert_run_optimize) for every kind: the form is chosen
// from the container's cardinality and its run count alone, by serialized size, and the kind it holds keeps a tie.
// A container that keeps its kind is returned as the very handle; a conversion reads the held payload once, straight
// into the new one (runs into an array or the words of a bitset, an array or a bitset into runs), with no copy of
// the values in between.
//
// On top of run_optimize, which never changes an array into a bitset or back, the array/bitset choice is remade
// here too: a bitset holds from bitset_threshold on and where it is not larger than the array, an array below.
// RunSelectionPolicy = run_selection_lazy leaves runs out of the choice (a run container then becomes the array
// or the bitset). Callers that want runs considered regardless of the bitmap's own policy pass run_selection_eager.
template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> optimize_container_for_storage(
    container_handle<Layout, CowPolicy> && container,
    std::size_t const bitset_threshold
);

// run_optimize()'s bitset arm: a bitset becomes runs when they are smaller, and is otherwise kept, never changed
// into an array. A bitset held below the array limit (a lazy fold's promotion, which CRoaring demotes before
// run_optimize sees it) becomes runs only when they are smaller than its array form too. Decided from the words
// and the cardinality, and the very handle is returned when the bitset stays.
// [croaring-ref] deps/croaring/src/containers/convert.c:convert_run_optimize
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> optimize_bitset_run_only( container_handle<Layout, CowPolicy> && container );

template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> optimize_container_keep_bitsets(
    container_handle<Layout, CowPolicy> && container,
    std::size_t const bitset_threshold
);

// make_container_from_sorted_values for one chunk's values as the bitmap is handed them: whole keys, ascending,
// duplicates allowed. Built straight into the container's payload with no staging copy of the low parts, as the
// reference does: from the threshold on, the form is decided first, as make_container_from_sorted_values decides
// it, from the distinct values and their runs counted on the keys, and a bitset is scattered straight from them;
// otherwise the low parts are copied into an array, which make_container_from_filled_array settles (an eager
// policy may prefer runs).
// [croaring-ref] deps/croaring/src/roaring_array.c:ra_append (each chunk is appended in its final form)
template <typename Layout, typename CowPolicy = cow_value_semantics, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> make_container_from_sorted_keys(
    std::span<typename Layout::key_type const> const sorted_keys,
    std::size_t const bitset_threshold
);

// Flip of [begin, end] in a run container: the range joins the runs as one more
// exclusive-or append (run_container_negation_range), then the result takes the
// smallest of the three forms.
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline container_handle<Layout, CowPolicy> flip_run_range(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    std::size_t const bitset_threshold
);

// Flip of [begin, end] in a bitset: the words flip in place, and the result is an
// array again once it falls below the bitset threshold (the words are flipped back
// when the allocation of that array fails).
template <typename Layout, typename CowPolicy>
[[nodiscard]] inline container_handle<Layout, CowPolicy> flip_bitset_range(
    container_handle<Layout, CowPolicy> && container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    std::size_t const bitset_threshold
);

// Applies add/remove/flip of the closed range [begin, end] to one chunk's
// container (an empty handle for an absent chunk), except for an add or a remove on a run
// container that holds values: apply_range_to_runs() does that in place. An allocation the result needs
// (a copy of shared values, growth, the words of a range that reaches the bitset
// threshold) fails before the container changes. A change of form that an add or
// remove makes after editing in place only saves space, and is left out when it
// cannot be allocated.
template <typename Layout, typename CowPolicy, typename RunSelectionPolicy = run_selection_eager>
[[nodiscard]] inline container_handle<Layout, CowPolicy> apply_range_to_container(
    container_handle<Layout, CowPolicy> && container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    range_operation const op,
    std::size_t const bitset_threshold
);

} // namespace frsr::roaring::detail
