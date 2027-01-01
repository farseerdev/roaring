#pragma once

#include <frsr/roaring/container_layout.hpp>
#include <frsr/roaring/lookup_order.hpp>
#include <frsr/roaring/run.hpp>
#include <frsr/roaring/sorted_search.hpp>

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>

#ifdef FRSR_ROARING_HAS_PSI_VM
#   include <psi/vm/containers/heap_vector.hpp>
#else
#   include <vector>
#endif

namespace frsr::roaring {

namespace detail {
#ifdef FRSR_ROARING_HAS_PSI_VM
    template <typename T>
    using heap_vector = psi::vm::heap_vector<T, std::uint32_t>;
#else
    template <typename T>
    using heap_vector = std::vector<T>;
#endif
} // namespace detail

template <std::unsigned_integral LowType>
[[nodiscard]] inline int32_t interleaved_binary_search(
    run<LowType> const * array,
    int32_t lenarray,
    LowType const ikey
);

namespace detail {

// Whether one of the `count` runs covers `value`, found without a branch on a compare: the search of lookup_order::random. The list
// is cut to a quarter by three compares that do not wait for each other. Not inlined, as array_container_contains is not: the loop
// at every call site would cost code size and give the lookups in the other containers registers to save.
template <std::unsigned_integral LowType>
[[ nodiscard, gnu::noinline ]] inline bool run_list_contains_branchless( run<LowType> const * runs, std::uint32_t count, LowType const value ) noexcept {
    if ( count == 0 ) { return false; }
    // The last run that begins at or before the value stays in the list; when there is none, the first run does.
    while ( count >= 4 ) {
        auto const quarter{ count / 4 };
        auto const lower{ select_unpredictable( runs[     quarter ].begin <= value, runs +     quarter, runs               ) };
        auto const upper{ select_unpredictable( runs[ 3 * quarter ].begin <= value, runs + 3 * quarter, runs + 2 * quarter ) };
        runs = select_unpredictable( runs[ 2 * quarter ].begin <= value, upper, lower );
        count -= 3 * quarter;
    }
    // One to three runs are left. `middle` is 0 or 1 and `last - middle` too, so each step is the compare's bit or nothing. (Sums and
    // not two selects: GCC makes a branch of the last select.)
    auto const middle{ count / 2 };
    auto const last  { count - 1 };
    runs += ( middle & std::uint32_t{ runs[ middle ].begin <= value } ) + ( ( last - middle ) & std::uint32_t{ runs[ last ].begin <= value } );
    return ( runs->begin <= value ) & ( value <= runs->end );
}

// Whether one of the `count` runs covers `value`.
template <lookup_order order, std::unsigned_integral LowType>
[[ nodiscard, gnu::always_inline ]] inline bool run_list_contains( run<LowType> const * const runs, std::int32_t const count, LowType const value ) noexcept {
    if constexpr ( order == lookup_order::random ) { return run_list_contains_branchless( runs, static_cast<std::uint32_t>( count ), value ); }
    // interleaved_binary_search returns the run index when value exactly equals a run's
    // begin, else -(insertion_point + 1). A run covers the closed interval [begin, end],
    // so on an inexact match we must still test the run immediately before the insertion
    // point (the last run with begin < value) against its end.
    // [croaring-ref] deps/croaring/src/containers/run.c:run_container_contains
    auto index{ interleaved_binary_search( runs, count, value ) };
    if ( index >= 0 ) {
        return true;
    }
    index = -index - 2;
    if ( index < 0 ) {
        return false;
    }
    return value <= runs[ static_cast<std::uint32_t>( index ) ].end;
}

// How many of the `count` runs begin at or before `value`: the index of the first one that begins above it.
template <std::unsigned_integral LowType>
[[nodiscard]] inline std::uint32_t runs_beginning_up_to( run<LowType> const * const runs, std::uint32_t const count, LowType const value ) noexcept {
    auto const found{ interleaved_binary_search( runs, static_cast<std::int32_t>( count ), value ) };
    return static_cast<std::uint32_t>( found >= 0 ? found + 1 : -found - 1 );
}

// Membership tests of ascending values, none of them above the last run's end, in a list of runs. The run of the first value is
// found with the search contains() uses, which answers soonest when its branches are predicted. A later value is looked for
// in the run the one before it ended in, in the next one, and then in the whole list without branches: which run a value of
// a short sequence falls into is hard to predict, and searches that do not depend on each other overlap.
template <std::unsigned_integral LowType>
class ascending_run_lookup {
public:
    ascending_run_lookup( run<LowType> const * const runs, std::uint32_t const count, LowType const first ) noexcept : runs_{ runs }, count_{ count }, at_{ runs } {
        auto const up_to_first{ runs_beginning_up_to( runs, count, first ) };
        if ( up_to_first != 0 ) { at_ += up_to_first - 1; }
    }

    [[nodiscard]] [[gnu::always_inline]] bool contains( LowType const value ) noexcept {
        assert( value <= runs_[ count_ - 1 ].end );
        if ( at_->end < value ) {
            ++at_;
            if ( at_->end < value ) { at_ = first_run_reaching( value ); }
        }
        return at_->begin <= value;
    }

private:
    // The first run that does not end below `value`; there is one.
    [[nodiscard]] [[gnu::always_inline]] run<LowType> const * first_run_reaching( LowType const value ) const noexcept {
        return first_not_below( runs_, count_, [ value ]( run<LowType> const * const entry ) noexcept { return entry->end < value; } );
    }

    run<LowType> const * runs_;
    std::size_t          count_;
    run<LowType> const * at_;
};

// The runs from `at` on move by one place: up, with `run` in the place they leave, or down, over the run at `at`.
template <typename Runs>
inline void insert_run( Runs & runs, std::uint32_t const at, typename Runs::value_type const run ) {
    auto const above{ static_cast<std::uint32_t>( runs.size() ) - at };
    runs.push_back( run );
    auto * const place{ runs.data() + at };
    std::memmove( place + 1, place, std::size_t{ above } * sizeof( run ) );
    *place = run;
}
template <typename Runs>
inline void erase_run( Runs & runs, std::uint32_t const at ) noexcept {
    auto   const above{ static_cast<std::uint32_t>( runs.size() ) - at - 1U };
    auto * const place{ runs.data() + at };
    std::memmove( place, place + 1, std::size_t{ above } * sizeof( *place ) );
    runs.pop_back();
}

// One value added to a sorted list of runs: a vector of them, or the payload of a container. The run it joins is changed
// where it is, or the runs above it move by one place; a list that must grow does so before anything changes. Whether
// the list lacked the value; the caller keeps the count of the values.
// [croaring-ref] deps/croaring/src/containers/run.c:run_container_add
template <typename Runs, std::unsigned_integral LowType>
[[ nodiscard, gnu::always_inline ]] inline bool add_to_runs( Runs & runs, LowType const value ) {
    auto * const list { runs.data() };
    auto   const count{ static_cast<std::uint32_t>( runs.size() ) };
    auto   const next { runs_beginning_up_to( list, count, value ) };
    if ( next != 0 && value <= list[ next - 1U ].end ) {
        return false;
    }
    auto const joins_below{ next != 0     && std::size_t{ list[ next - 1U ].end } + 1U == value };
    auto const joins_above{ next != count && std::size_t{ value } + 1U == list[ next ].begin    };
    if ( joins_below && joins_above ) {
        list[ next - 1U ].end = list[ next ].end;
        erase_run( runs, next );
    } else if ( joins_below ) {
        list[ next - 1U ].end = value;
    } else if ( joins_above ) {
        list[ next ].begin = value;
    } else {
        insert_run( runs, next, { value, value } );
    }
    return true;
}

// One value taken out of a list of runs, in place as add_to_runs() is. Whether the list held it.
// [croaring-ref] deps/croaring/include/roaring/containers/run.h:run_container_remove
template <typename Runs, std::unsigned_integral LowType>
[[ nodiscard, gnu::always_inline ]] inline bool remove_from_runs( Runs & runs, LowType const value ) {
    auto * const list{ runs.data() };
    auto   const next{ runs_beginning_up_to( list, static_cast<std::uint32_t>( runs.size() ), value ) };
    if ( next == 0 || value > list[ next - 1U ].end ) {
        return false;
    }
    auto const [ begin, end ]{ list[ next - 1U ] };
    if ( begin == end ) {
        erase_run( runs, next - 1U );
    } else if ( value == begin ) {
        list[ next - 1U ].begin = static_cast<LowType>( value + 1U );
    } else {
        if ( value != end ) { insert_run( runs, next, { static_cast<LowType>( value + 1U ), end } ); }
        runs[ next - 1U ].end = static_cast<LowType>( value - 1U );
    }
    return true;
}

// The values of the runs [ first, last ).
template <std::unsigned_integral LowType>
[[nodiscard]] inline std::size_t values_in_runs( run<LowType> const * first, run<LowType> const * const last ) noexcept {
    std::size_t total{ 0 };
    for ( ; first != last; ++first ) { total += std::size_t{ first->end } - first->begin + 1U; }
    return total;
}

// The runs [ first, last ) of the list give way to the runs of `with`, and the runs above them move once. A list that must
// grow does so before anything changes.
template <typename Runs>
inline void replace_runs( Runs & runs, std::size_t const first, std::size_t const last, std::span<typename Runs::value_type const> const with ) {
    using size_type = decltype( runs.size() );
    auto const held  { static_cast<std::size_t>( runs.size() ) };
    auto const result{ first + with.size() + ( held - last ) };
    if ( result > held ) { runs.resize( static_cast<size_type>( result ) ); }
    auto * const place{ runs.data() + first };
    if ( result != held ) { std::memmove( place + with.size(), runs.data() + last, ( held - last ) * sizeof( *place ) ); }
    std::ranges::copy( with, place );
    if ( result < held ) { runs.resize( static_cast<size_type>( result ) ); }
}

// The values [ begin, end ] added to a sorted list of runs, in place as add_to_runs() adds one: the runs the range overlaps
// or touches become one run with it. How many values the list lacked.
// [croaring-ref] deps/croaring/include/roaring/containers/run.h:run_container_add_range
template <typename Runs, std::unsigned_integral LowType>
[[nodiscard]] inline std::size_t add_range_to_runs( Runs & runs, LowType const begin, LowType const end ) {
    using run_type = run<LowType>;
    run_type const * const list { runs.data() };
    run_type const * const above{ list + runs.size() };
    auto const next { runs_beginning_up_to( list, static_cast<std::uint32_t>( runs.size() ), begin ) };
    auto const first{ list + next - ( next != 0 && begin <= std::size_t{ list[ next - 1U ].end } + 1U ) };
    auto const last { gallop_partition_point( list + next, above, [ end ]( run_type const & current ) noexcept { return current.begin <= std::size_t{ end } + 1U; } ) };
    run_type joined{ begin, end };
    if ( first != last ) { joined = { std::min( begin, first->begin ), std::max( end, last[ -1 ].end ) }; }
    auto const added{ values_in_runs( &joined, &joined + 1 ) - values_in_runs( first, last ) };
    if ( added != 0 ) { replace_runs( runs, static_cast<std::size_t>( first - list ), static_cast<std::size_t>( last - list ), { &joined, 1 } ); }
    return added;
}

// The values [ begin, end ] taken out of a sorted list of runs, in place: of the runs the range meets, the part of the first one
// below it and the part of the last one above it are left. How many values the list held.
// [croaring-ref] deps/croaring/include/roaring/containers/run.h:run_container_remove_range
template <typename Runs, std::unsigned_integral LowType>
[[nodiscard]] inline std::size_t remove_range_from_runs( Runs & runs, LowType const begin, LowType const end ) {
    using run_type = run<LowType>;
    run_type const * const list { runs.data() };
    run_type const * const above{ list + runs.size() };
    auto const next { runs_beginning_up_to( list, static_cast<std::uint32_t>( runs.size() ), begin ) };
    auto const first{ list + next - ( next != 0 && begin <= list[ next - 1U ].end ) };
    auto const last { gallop_partition_point( list + next, above, [ end ]( run_type const & current ) noexcept { return current.begin <= end; } ) };
    if ( first == last ) { return 0; }
    run_type    left[ 2 ];
    std::size_t count{ 0 };
    if ( first->begin < begin          ) { left[ count++ ] = { first->begin, static_cast<LowType>( begin - 1U ) }; }
    if ( end          < last[ -1 ].end ) { left[ count++ ] = { static_cast<LowType>( end + 1U ), last[ -1 ].end }; }
    auto const removed{ values_in_runs( first, last ) - values_in_runs( left, left + count ) };
    replace_runs( runs, static_cast<std::size_t>( first - list ), static_cast<std::size_t>( last - list ), { left, count } );
    return removed;
}

} // namespace detail

template <std::unsigned_integral Key>
struct run_container {
    using layout_type = container_layout<Key>;
    using low_type = typename layout_type::low_type;
    using run_type = run<low_type>;
    using run = run_type;
    using cardinality_type = std::conditional_t<
        ( layout_type::low_domain_size <= std::numeric_limits<std::uint16_t>::max() ),
        std::uint16_t,
        std::uint32_t
    >;

    [[nodiscard]] [[gnu::hot]] [[gnu::always_inline]] bool contains( low_type const value ) const noexcept {
        return detail::run_list_contains<lookup_order::ascending>( runs.data(), static_cast<std::int32_t>( runs.size() ), value );
    }

    [[nodiscard]] bool add( low_type const value ) {
        auto const added{ detail::add_to_runs( runs, value ) };
        cardinality += added;
        return added;
    }

    [[nodiscard]] bool remove( low_type const value ) {
        auto const removed{ detail::remove_from_runs( runs, value ) };
        cardinality -= removed;
        return removed;
    }

    void add_closed_range( low_type const begin, low_type const end ) {
        if ( begin <= end ) { cardinality += static_cast<cardinality_type>( detail::add_range_to_runs( runs, begin, end ) ); }
    }

    void remove_closed_range( low_type const begin, low_type const end ) {
        if ( begin <= end ) { cardinality -= static_cast<cardinality_type>( detail::remove_range_from_runs( runs, begin, end ) ); }
    }

    [[nodiscard]] std::size_t size() const noexcept { return static_cast<std::size_t>( cardinality ); }

    [[nodiscard]] low_type first() const noexcept {
        assert( !runs.empty() );
        return runs.front().begin;
    }

    // The value after `value`, or layout_type::no_next.
    [[nodiscard]] typename layout_type::next_type next_after( low_type const value ) const noexcept {
        auto const it{ std::ranges::lower_bound( runs, value, {}, &run_type::end ) };
        if ( it == runs.end() ) {
            return layout_type::no_next;
        }
        if ( value < it->begin ) {
            return it->begin;
        }
        if ( value < it->end ) {
            return static_cast<low_type>( value + 1U );
        }
        auto next{ it + 1 };
        if ( next == runs.end() ) {
            return layout_type::no_next;
        }
        return next->begin;
    }

    template <typename F>
    void for_each( F && f ) const {
        for ( auto const & current : runs ) {
            for ( auto value{ current.begin }; ; ++value ) {
                f( value );
                if ( value == current.end ) {
                    break;
                }
            }
        }
    }

    void recalculate_cardinality() noexcept {
        cardinality = 0;
        for ( auto const & current : runs ) {
            cardinality += static_cast<cardinality_type>(
                static_cast<std::size_t>( current.end ) - static_cast<std::size_t>( current.begin ) + 1U
            );
        }
    }

    detail::heap_vector<run_type> runs;
    cardinality_type cardinality{};
};

template <std::unsigned_integral LowType>
[[nodiscard]] inline int32_t interleaved_binary_search(
    run<LowType> const * array,
    int32_t lenarray,
    LowType const ikey
) {
    int32_t low = 0;
    int32_t high = lenarray - 1;
    while ( low <= high ) {
        int32_t middleIndex = ( low + high ) >> 1;
        auto const middleValue{ array[ middleIndex ].begin };
        if ( middleValue < ikey ) {
            low = middleIndex + 1;
        } else if ( middleValue > ikey ) {
            high = middleIndex - 1;
        } else {
            return middleIndex;
        }
    }
    return -( low + 1 );
}

} // namespace frsr::roaring
