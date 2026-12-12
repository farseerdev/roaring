#pragma once

// The members of array_ref and run_ref that change a container: adding and removing values and ranges. They are
// not small enough to be worth inlining at their callers, so container_handle.hpp declares them and the library holds
// them compiled for the layouts and copy-on-write policies of its bitmaps (src/container_handle.cpp). A translation
// unit that includes this file, as the tests do, gets the instantiations of any other layout it uses.

#include <frsr/roaring/container_handle.hpp>
#include <frsr/roaring/container_layout.hpp>

namespace frsr::roaring::detail {

template <typename Layout, typename CowPolicy>
auto array_ref<Layout, CowPolicy>::remove_sorted( std::span<low_type const> const sorted_values ) -> std::size_t {
    auto const cardinality{ values.size() };
    if ( cardinality == 0 || sorted_values.empty() || values.back() < sorted_values.front() ) {
        return 0;
    }
    auto       * const begin{ values.data() };
    auto       * const end  { begin + static_cast<std::ptrdiff_t>( cardinality ) };
    auto       * src{ std::lower_bound( begin, end, sorted_values.front() ) };  // prefix below the first removal is untouched
    auto       * dst{ src };
    auto const * rm    { sorted_values.data() };
    auto const * rm_end{ rm + sorted_values.size() };
    if ( sorted_values.size() * kSkewedIntersectRatioThreshold < cardinality ) {
        // Few removals against many values (as in add_sorted): the values below each removal move down as one
        // block, found by galloping up from the last one kept.
        for ( ; rm != rm_end && src != end; ++rm ) {
            auto const value{ *rm };
            auto * at{ src };
            if ( *at < value ) {
                auto known_below{ at };
                auto step{ std::ptrdiff_t{ 1 } };
                while ( end - known_below > step && known_below[ step ] < value ) {
                    known_below += step;
                    step        *= 2;
                }
                at = begin + first_not_below_in_window(
                    static_cast<std::size_t>( known_below - begin ), static_cast<std::size_t>( std::min( step, static_cast<std::ptrdiff_t>( end - known_below ) ) ),
                    [ = ]( std::size_t const index ) noexcept { return begin[ index ] < value; }
                );
            }
            if ( dst != src ) {
                std::memmove( dst, src, static_cast<std::size_t>( at - src ) * sizeof( low_type ) );
            }
            dst += at - src;
            src  = at;
            if ( src != end && *src == value ) {
                ++src;
            }
        }
    } else {
        // Line-aligned: under one cache line long, but on Zen it runs slower when it straddles a 64-byte boundary.
        FRSR_ROARING_LOOP_ALIGN while ( src != end && rm != rm_end ) {
            if      ( *src < *rm ) { *dst++ = *src++; }
            else if ( *src == *rm ) { ++src; ++rm; }
            else                   { ++rm; }  // removal value not present
        }
    }
    auto const removed{ static_cast<std::size_t>( src - dst ) };
    if ( removed != 0 ) {
        std::memmove( dst, src, static_cast<std::size_t>( end - src ) * sizeof( low_type ) );
        values.resize_uninitialized( static_cast<std::uint32_t>( cardinality - removed ) );
        sync_header();
    }
    return removed;
}

template <typename Layout, typename CowPolicy>
auto array_ref<Layout, CowPolicy>::add_sorted( std::span<low_type const> const sorted_values ) -> std::size_t {
    if ( sorted_values.empty() ) {
        return 0;
    }
    auto const cardinality{ values.size() };
    if ( cardinality == 0 || values.back() < sorted_values.front() ) {
        values.resize_uninitialized( static_cast<std::uint32_t>( cardinality + sorted_values.size() ) );
        std::memcpy(
            values.data() + cardinality,
            sorted_values.data(),
            sorted_values.size() * sizeof( low_type )
        );
        sync_header();
        return sorted_values.size();
    }

    auto const incoming{ sorted_values.size() };
    values.resize_uninitialized( static_cast<std::uint32_t>( cardinality + incoming ) );
    auto const added{ union_sorted_inplace( values.data(), cardinality, sorted_values.data(), incoming ) };
    if ( added != incoming ) {
        values.resize_uninitialized( static_cast<std::uint32_t>( cardinality + added ) );
    }
    sync_header();
    return added;
}

template <typename Layout, typename CowPolicy>
[[gnu::hot, gnu::always_inline]] auto array_ref<Layout, CowPolicy>::remove( low_type const value ) -> bool {
    auto const cardinality{ values.size() };
    if ( cardinality == 0 || values.back() < value ) {
        return false;
    }
    auto * const begin{ values.data() };
    auto * const end{ begin + static_cast<std::ptrdiff_t>( cardinality ) };
    auto * const loc{ std::lower_bound( begin, end, value ) };
    if ( loc == end || *loc != value ) {
        return false;
    }
    auto const remove_idx{ static_cast<std::size_t>( loc - begin ) };
    std::memmove(
        begin + remove_idx,
        begin + remove_idx + 1,
        ( cardinality - remove_idx - 1 ) * sizeof( low_type )
    );
    values.resize_uninitialized( cardinality - 1 );
    sync_header();
    return true;
}

template <typename Layout, typename CowPolicy>
auto array_ref<Layout, CowPolicy>::add_out_of_order( low_type const value ) -> bool {
    auto const cardinality{ values.size() };
    if ( cardinality == 0 || values.back() < value ) {
        // Append into a payload that must first grow (or is empty).
        values.push_back( value );
        handle_->set_cardinality( cardinality + 1U );
        if ( cardinality == 0 ) {
            handle_->set_endpoints( value, value );
        } else {
            handle_->set_max_value( value );
        }
        return true;
    }

    auto const * const begin{ values.data() };
    auto const loc{ std::lower_bound( begin, begin + static_cast<std::ptrdiff_t>( cardinality ), value ) };
    if ( loc != begin + static_cast<std::ptrdiff_t>( cardinality ) && *loc == value ) {
        return false;
    }
    auto const insert_idx{ static_cast<std::size_t>( loc - begin ) };
    values.resize_uninitialized( cardinality + 1 );
    auto * const data{ values.data() };
    std::memmove(
        data + insert_idx + 1,
        data + insert_idx,
        ( cardinality - insert_idx ) * sizeof( low_type )
    );
    data[ insert_idx ] = value;
    sync_header();
    return true;
}

template <typename Layout, typename CowPolicy>
void run_ref<Layout, CowPolicy>::from_sorted_values( std::span<low_type const> const sorted_values ) {
    runs.clear();
    if ( sorted_values.empty() ) {
        sync_header();
        return;
    }

    auto current_begin{ sorted_values.front() };
    auto current_end{ current_begin };
    for ( auto index{ std::size_t{ 1 } }; index < sorted_values.size(); ++index ) {
        auto const value{ sorted_values[ index ] };
        if ( value == current_end || ( current_end != std::numeric_limits<low_type>::max() && value == static_cast<low_type>( current_end + 1U ) ) ) {
            current_end = value;
            continue;
        }
        runs.push_back( run_type{ current_begin, current_end } );
        current_begin = value;
        current_end = value;
    }
    runs.push_back( run_type{ current_begin, current_end } );
    sync_header();
}

template <typename Layout, typename CowPolicy>
void run_ref<Layout, CowPolicy>::remove_closed_range( low_type const begin, low_type const end ) {
    if ( begin > end || runs.empty() ) {
        return;
    }

    ::frsr::roaring::detail::heap_vector<run_type> updated;
    updated.reserve( static_cast<std::uint32_t>( runs.size() + 1U ) );
    for ( auto const & current : runs ) {
        if ( current.end < begin || end < current.begin ) {
            updated.push_back( current );
            continue;
        }

        if ( current.begin < begin ) {
            updated.push_back( run_type{ current.begin, static_cast<low_type>( begin - 1U ) } );
        }
        if ( end < current.end && end != std::numeric_limits<low_type>::max() ) {
            updated.push_back( run_type{ static_cast<low_type>( end + 1U ), current.end } );
        }
    }

    runs.assign( { updated.data(), updated.size() } );
    sync_header();
}

template <typename Layout, typename CowPolicy>
void run_ref<Layout, CowPolicy>::add_closed_range( low_type const begin, low_type const end ) {
    if ( begin > end ) {
        return;
    }

    ::frsr::roaring::detail::heap_vector<run_type> merged;
    merged.reserve( static_cast<std::uint32_t>( runs.size() + 1U ) );

    auto new_begin{ begin };
    auto new_end{ end };
    auto inserted{ false };
    auto const separated_before{ []( run_type const & current, low_type const next_begin ) noexcept {
        return static_cast<std::size_t>( current.end ) + 1U < static_cast<std::size_t>( next_begin );
    } };
    auto const separated_after{ []( low_type const previous_end, run_type const & current ) noexcept {
        return static_cast<std::size_t>( previous_end ) + 1U < static_cast<std::size_t>( current.begin );
    } };

    for ( auto const & current : runs ) {
        if ( separated_before( current, begin ) ) {
            merged.push_back( current );
            continue;
        }
        if ( separated_after( end, current ) ) {
            if ( !inserted ) {
                merged.push_back( run_type{ new_begin, new_end } );
                inserted = true;
            }
            merged.push_back( current );
            continue;
        }
        new_begin = std::min( new_begin, current.begin );
        new_end = std::max( new_end, current.end );
    }

    if ( !inserted ) {
        merged.push_back( run_type{ new_begin, new_end } );
    }

    runs.assign( { merged.data(), merged.size() } );
    sync_header();
}

template <typename Layout, typename CowPolicy>
auto run_ref<Layout, CowPolicy>::add_sorted( std::span<low_type const> const sorted_values ) -> std::size_t {
    assert( std::ranges::adjacent_find( sorted_values, std::greater_equal<>{} ) == sorted_values.end() );
    if ( sorted_values.empty() ) {
        return 0;
    }

    auto const batch_front{ sorted_values.front() };
    auto const batch_back { sorted_values.back () };
    auto const run_count  { runs.size() };

    // The first run that is not strictly separated from the batch's first value.
    auto const first_touched{ static_cast<std::uint32_t>( std::partition_point(
        runs.begin(), runs.end(),
        [ batch_front ]( run_type const & current ) noexcept {
            return static_cast<std::size_t>( current.end ) + 1U < static_cast<std::size_t>( batch_front );
        }
    ) - runs.begin() ) };

    // Values between two members of one run are in that run.
    if ( first_touched != run_count && runs[ first_touched ].begin <= batch_front && batch_back <= runs[ first_touched ].end ) {
        return 0;
    }

    // How many runs the batch opens, at most one per maximal consecutive group that does not lie wholly inside
    // an existing run (one forward pass over the groups, each located in the run list by binary search from the
    // previous). The count only decides how the result is stored, so it stops as soon as that is settled: once
    // the runs opened outnumber the spare capacity the payload grows, and when the groups alone cannot take the
    // result past the doubled capacity, the grown size does not depend on the exact count either.
    auto groups{ std::uint32_t{ 1 } };
    for ( auto index{ std::size_t{ 1 } }; index < sorted_values.size(); ++index ) {
        groups += static_cast<std::uint32_t>( std::size_t{ sorted_values[ index ] } != std::size_t{ sorted_values[ index - 1 ] } + 1U );
    }
    auto const capacity  { runs.capacity() };
    auto const stop_after{ std::uint64_t{ run_count } + groups <= std::uint64_t{ capacity } * 2U ? capacity - run_count : std::numeric_limits<std::uint32_t>::max() };
    auto opened{ std::uint32_t{ 0 } };
    {
        auto cursor{ std::size_t{ first_touched } };
        for ( auto batch{ sorted_values.begin() }; batch != sorted_values.end() && opened <= stop_after; ) {
            auto const group_begin{ std::size_t{ *batch } };
            auto group_end{ group_begin };
            for ( ++batch; batch != sorted_values.end() && std::size_t{ *batch } == group_end + 1U; ++batch ) {
                group_end = *batch;
            }
            cursor = static_cast<std::size_t>( gallop_partition_point(
                runs.begin() + static_cast<std::ptrdiff_t>( cursor ), runs.end(),
                [ group_begin ]( run_type const & current ) noexcept { return std::size_t{ current.end } < group_begin; }
            ) - runs.begin() );
            opened += static_cast<std::uint32_t>( !( cursor != run_count && std::size_t{ runs[ cursor ].begin } <= group_begin && group_end <= std::size_t{ runs[ cursor ].end } ) );
        }
    }
    if ( opened == 0 ) {
        return 0;
    }

    // The merge reads the original runs from `source` and writes the result to `data`. Within the payload
    // the suffix is first moved up by the number of runs the batch opens. When that does not fit, the
    // result is written straight into the larger block the payload moves to, so the runs are copied once
    // (a reserve would copy them all across, and the merge would then move the suffix again).
    auto const suffix_count{ run_count - first_touched };
    auto grown{ typename container_handle<Layout, CowPolicy>::template grown_payload<run_type>{} };
    run_type * data;
    run_type const * source;
    auto const fits    { run_count + opened <= capacity };
    auto const in_place{ fits && handle_->payload_is_unshared() };
    if ( in_place ) {
        data = runs.data();
        std::memmove( data + first_touched + opened, data + first_touched, std::size_t{ suffix_count } * sizeof( run_type ) );
        source = data + opened;
    } else {
        grown  = fits
            ? handle_->template allocate_replacement_payload<run_type>( capacity )
            : handle_->template allocate_grown_payload<run_type>( run_count + ( opened > stop_after ? groups : opened ) );
        data   = grown.data;
        source = runs.data();
        std::memcpy( data, source, std::size_t{ first_touched } * sizeof( run_type ) );
    }

    auto read { std::size_t{ first_touched } };
    auto const read_end{ std::size_t{ run_count } };
    auto write{ std::size_t{ first_touched } };
    auto added{ std::size_t{ 0 } };

    auto const overlap{ []( std::size_t const begin, std::size_t const end, run_type const & current ) noexcept {
        auto const low { std::max( begin, std::size_t{ current.begin } ) };
        auto const high{ std::min( end  , std::size_t{ current.end   } ) };
        return high >= low ? high - low + 1U : std::size_t{ 0 };
    } };

    // One maximal consecutive group of the batch at a time: the runs strictly before it move as one block,
    // and the group joins every run it touches (the previous output run included, which an earlier group
    // may have stretched over it).
    auto batch{ sorted_values.begin() };
    auto const batch_end{ sorted_values.end() };
    while ( batch != batch_end ) {
        auto const group_begin{ std::size_t{ *batch } };
        auto group_end{ group_begin };
        for ( ++batch; batch != batch_end && std::size_t{ *batch } == group_end + 1U; ++batch ) {
            group_end = *batch;
        }

        auto const block_end{ static_cast<std::size_t>( gallop_partition_point(
            source + read, source + read_end,
            [ group_begin ]( run_type const & current ) noexcept { return std::size_t{ current.end } + 1U < group_begin; }
        ) - source ) };
        std::memmove( data + write, source + read, ( block_end - read ) * sizeof( run_type ) );
        write += block_end - read;
        read   = block_end;

        auto merged_begin{ group_begin };
        auto merged_end  { group_end   };
        auto already_present{ std::size_t{ 0 } };
        auto const absorb{ [ & ]( run_type const & current ) noexcept {
            already_present += overlap( group_begin, group_end, current );
            merged_begin = std::min( merged_begin, std::size_t{ current.begin } );
            merged_end   = std::max( merged_end  , std::size_t{ current.end   } );
        } };
        if ( write != 0 && std::size_t{ data[ write - 1 ].end } + 1U >= group_begin ) {
            absorb( data[ --write ] );
        }
        while ( read != read_end && std::size_t{ source[ read ].begin } <= merged_end + 1U ) {
            absorb( source[ read++ ] );
        }
        added += group_end - group_begin + 1U - already_present;
        data[ write++ ] = run_type{ static_cast<low_type>( merged_begin ), static_cast<low_type>( merged_end ) };
    }

    // The runs after the last group are untouched.
    std::memmove( data + write, source + read, ( read_end - read ) * sizeof( run_type ) );
    write += read_end - read;

    if ( !in_place ) {
        handle_->template adopt_grown_payload<run_type>( grown );
    }

    runs.resize_uninitialized( static_cast<std::uint32_t>( write ) );
    handle_->adjust_cardinality( static_cast<std::int32_t>( added ) );
    handle_->set_endpoints( data[ 0 ].begin, data[ write - 1 ].end );
    return added;
}

extern template class array_ref<default_layout<std::uint16_t>, cow_value_semantics>;
extern template class array_ref<default_layout<std::uint16_t>, cow_atomic_refcount>;
extern template class array_ref<default_layout<std::uint16_t>, cow_unsynchronized_refcount>;
extern template class array_ref<default_layout<std::uint32_t>, cow_value_semantics>;
extern template class array_ref<default_layout<std::uint32_t>, cow_atomic_refcount>;
extern template class array_ref<default_layout<std::uint32_t>, cow_unsynchronized_refcount>;
extern template class array_ref<default_layout<std::uint64_t>, cow_value_semantics>;
extern template class array_ref<default_layout<std::uint64_t>, cow_atomic_refcount>;
extern template class array_ref<default_layout<std::uint64_t>, cow_unsynchronized_refcount>;
extern template class run_ref<default_layout<std::uint16_t>, cow_value_semantics>;
extern template class run_ref<default_layout<std::uint16_t>, cow_atomic_refcount>;
extern template class run_ref<default_layout<std::uint16_t>, cow_unsynchronized_refcount>;
extern template class run_ref<default_layout<std::uint32_t>, cow_value_semantics>;
extern template class run_ref<default_layout<std::uint32_t>, cow_atomic_refcount>;
extern template class run_ref<default_layout<std::uint32_t>, cow_unsynchronized_refcount>;
extern template class run_ref<default_layout<std::uint64_t>, cow_value_semantics>;
extern template class run_ref<default_layout<std::uint64_t>, cow_atomic_refcount>;
extern template class run_ref<default_layout<std::uint64_t>, cow_unsynchronized_refcount>;

} // namespace frsr::roaring::detail
