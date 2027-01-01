#pragma once

// Out-of-class definitions of the bitmap members that are too large to inline into a caller. This header is
// internal to the library: it is compiled once, in src/, for the instantiations bitmap.hpp declares extern. The
// tests and benchmarks that instantiate any other bitmap (another key type, container set or policy) include it
// through the private include directory of their targets.

#include <frsr/roaring/bitmap.hpp>
#include "bitset_ops.hpp"
#include "array_ops.hpp"
#include "run_ops.hpp"
#include "chunk_tree_definitions.hpp"
#include "container_handle_definitions.hpp"
#include "container_conversion_definitions.hpp"
#include "container_range_definitions.hpp"
#include "container_ops.hpp"
#include "interop_engine.hpp"
#include "serialization.hpp"

#define FRSR_ROARING_BITMAP bitmap<Key, ContainerSet, CowPolicy, RunSelectionPolicy>
#define FRSR_ROARING_BITMAP_TEMPLATE \
    template <std::unsigned_integral Key, typename ContainerSet, typename CowPolicy, typename RunSelectionPolicy> \
        requires detail::valid_container_set<Key, ContainerSet>

namespace frsr::roaring {

// ---- containers made from sorted values: defined first, for the members below that call them ----

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::make_policy_container_from_sorted_keys(
        std::span<key_type const> const sorted_keys,
        std::uint16_t const bitset_threshold
    ) -> handle_type {
    if constexpr ( uses_default_container_set ) {
        return detail::make_container_from_sorted_keys<layout_type, CowPolicy, RunSelectionPolicy>( sorted_keys, bitset_threshold );
    } else {
        detail::small_array_values<low_type> values;
        for ( auto const key : sorted_keys ) {
            auto const low{ layout_type::low_key( key ) };
            if ( values.empty() || values.back() != low ) {
                values.push_back( low );
            }
        }
        return make_policy_container_from_sorted_vector( std::move( values ), bitset_threshold );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
template <typename ForcedRunSelectionPolicy>
auto FRSR_ROARING_BITMAP::make_policy_container_from_sorted_vector(
        detail::small_array_values<low_type> && sorted_values,
        std::uint16_t const bitset_threshold
    ) -> handle_type {
    if constexpr ( uses_default_container_set ) {
        return detail::make_container_from_sorted_vector<layout_type, CowPolicy, ForcedRunSelectionPolicy>(
            std::move( sorted_values ),
            bitset_threshold
        );
    } else {
        if ( sorted_values.empty() ) {
            return handle_type{};
        }

        auto const value_count{ sorted_values.size() };
        auto const array_bytes{ value_count * sizeof( low_type ) };
        auto const bitset_bytes{ layout_type::word_count * sizeof( std::uint64_t ) };
        auto best_non_run_bytes{ array_bytes };
        if constexpr ( supports_bitset_container ) {
            if ( value_count >= bitset_threshold && bitset_bytes <= array_bytes ) {
                best_non_run_bytes = bitset_bytes;
            }
        }

        if constexpr ( supports_run_container && ForcedRunSelectionPolicy::eager ) {
            if ( auto run{ detail::try_make_run_from_sorted_values_capped<layout_type>(
                     { sorted_values.data(), sorted_values.size() },
                     best_non_run_bytes
                 ) } ) {
                return detail::handle_from_run_container<layout_type, CowPolicy>( *run );
            }
        }

        if constexpr ( supports_bitset_container ) {
            if ( value_count >= bitset_threshold && bitset_bytes <= array_bytes ) {
                return detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { sorted_values.data(), sorted_values.size() } );
            }
        }
        return handle_type::make_array_from_sorted( { sorted_values.data(), sorted_values.size() } );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
template <typename ForcedRunSelectionPolicy>
auto FRSR_ROARING_BITMAP::make_policy_container_from_sorted_values(
        std::span<low_type const> const sorted_values,
        std::uint16_t const bitset_threshold
    ) -> handle_type {
    if constexpr ( uses_default_container_set ) {
        return detail::make_container_from_sorted_values<layout_type, CowPolicy, ForcedRunSelectionPolicy>( sorted_values, bitset_threshold );
    } else {
        detail::small_array_values<low_type> values;
        values.assign( sorted_values.begin(), sorted_values.end() );
        return make_policy_container_from_sorted_vector<ForcedRunSelectionPolicy>( std::move( values ), bitset_threshold );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::byte_size() const noexcept -> size_type {
    auto total{ chunks_.entry_bytes() };
    for ( auto const & slot : chunks_.slots() ) {
        total += detail::container_byte_size( slot );
    }
    return total;
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::data_byte_size() const noexcept -> size_type {
    auto total{ chunks_.size() * chunk_descriptor_bytes };
    for ( auto const & slot : chunks_.slots() ) {
        total += detail::container_byte_size( slot );
    }
    return total;
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::estimated_data_byte_size() const noexcept -> size_type {
    if constexpr ( chunk_store_type::wide ) {
        return data_byte_size();
    } else {
        auto const slots{ chunks_.slots() };
        auto const n{ slots.size() };
        if ( n == 0 ) { return 0; }
        constexpr std::size_t max_samples{ 8 };
        auto const step{ std::max<std::size_t>( 1, n / max_samples ) };
        std::size_t sum{ 0 }, taken{ 0 };
        for ( auto i{ step / 2 }; i < n && taken < max_samples; i += step, ++taken ) {
            sum += detail::container_byte_size( slots[ i ] );
        }
        return static_cast<size_type>( n * chunk_descriptor_bytes + sum * n / taken );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
char const * FRSR_ROARING_BITMAP::validate( bool const canonical_kinds ) const noexcept {
    if ( auto const * const problem{ chunks_.validate() } ) {
        return problem;
    }
    size_type total{ 0 };
    chunk_type previous{};
    for ( auto at{ chunks_.begin() }; at != chunks_.end(); ++at ) {
        auto const key{ chunks_.key( at ) };
        if ( at != chunks_.begin() && !( previous < key ) ) {
            return "chunk keys are not strictly ascending";
        }
        previous = key;
        auto const & slot{ chunks_.slot( at ) };
        auto const cardinality{ static_cast<size_type>( slot.cardinality() ) };
        if ( cardinality == 0 ) {
            return "a chunk holds an empty container";
        }
        switch ( slot.kind() ) {
            case detail::container_kind::array: {
                auto const & values{ slot.as_array().values };
                if ( static_cast<size_type>( values.size() ) != cardinality ) { return "an array's cardinality header differs from its length"; }
                // an image in the portable format brings an array of the threshold itself (the reference's limit)
                if ( supports_bitset_container && cardinality > array_to_bitset_threshold ) { return "an array holds more values than the array limit"; }
                if ( canonical_kinds && supports_bitset_container && cardinality >= array_to_bitset_threshold ) { return "an array holds as many values as a bitset"; }
                for ( size_type i{ 1 }; i < cardinality; ++i ) {
                    if ( !( values[ i - 1 ] < values[ i ] ) ) { return "an array's values are not strictly ascending"; }
                }
                break;
            }
            case detail::container_kind::bitset: {
                auto const & words{ slot.as_bitset().words.as_array() };
                size_type bits{ 0 };
                for ( size_type w{ 0 }; w < layout_type::word_count; ++w ) { bits += static_cast<size_type>( std::popcount( words[ w ] ) ); }
                if ( bits != cardinality ) { return "a bitset's cardinality header differs from its popcount"; }
                if ( canonical_kinds && cardinality < array_to_bitset_threshold ) { return "a bitset holds no more values than the array limit"; }
                break;
            }
            case detail::container_kind::run: {
                size_type counted{ 0 };
                bool      first_run{ true };
                low_type  previous_end{};
                for ( auto const & run : slot.as_run().runs ) {
                    if ( run.end < run.begin ) { return "a run ends before it begins"; }
                    if ( !first_run && !( previous_end < run.begin ) ) { return "runs overlap or are out of order"; }
                    if ( !first_run && run.begin - previous_end == 1 ) { return "two runs touch and should be one"; }
                    first_run    = false;
                    previous_end = run.end;
                    counted     += static_cast<size_type>( run.end - run.begin ) + 1U;
                }
                if ( counted != cardinality ) { return "a run container's cardinality header differs from its runs"; }
                break;
            }
        }
        total += cardinality;
    }
    if ( total != size_ ) { return "the size differs from the sum of the container cardinalities"; }
    return nullptr;
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::statistics() const noexcept -> container_statistics {
    container_statistics result;
    for ( auto const & slot : chunks_.slots() ) {
        if ( slot.holds_array() ) {
            ++result.array_containers;
        } else if ( slot.holds_run() ) {
            ++result.run_containers;
        } else {
            ++result.bitset_containers;
        }
    }
    return result;
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::back() const noexcept -> key_type {
    // A chunk is never empty, so the chunk table answers this; it is also what the next line reads.
    if ( chunks_.empty() ) {
        return {};
    }
    auto const last{ chunks_.prev( chunks_.end() ) };
    return layout_type::compose( chunks_.key( last ), detail::container_last( chunks_.slot( last ) ) );
}

FRSR_ROARING_BITMAP_TEMPLATE
bool FRSR_ROARING_BITMAP::intersects( bitmap const & other ) const noexcept {

    auto left { chunks_.begin() };
    auto right{ other.chunks_.begin() };
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            ++left;
        } else if ( right_key < left_key ) {
            ++right;
        } else {
            if ( detail::container_intersects( chunks_.slot( left ), other.chunks_.slot( right ) ) ) {
                return true;
            }
            ++left;
            ++right;
        }
    }
    return false;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::add_many_sorted( std::span<key_type const> const sorted_values ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this, sorted_values ] { return holds_all( sorted_values ); } ) ) {
            return;
        }
    }
    for_each_chunk_group( sorted_values, [ & ]( chunk_type const chunk, std::span<key_type const> const keys, auto const low_parts ) {
        auto const at{ chunks_.lower_bound( chunk ) };
        if ( at == chunks_.end() || chunks_.key( at ) != chunk ) {
            auto const lows{ low_parts() };
            chunks_.insert( at, chunk, make_policy_container_from_sorted_values( lows, array_to_bitset_threshold ) );
            size_ += lows.size();
        } else {
            auto & slot{ chunks_.slot( at ) };
            if ( may_fail_past_array_limit( slot, keys.size() ) ) [[unlikely]] {
                merge_past_array_limit( slot, [ & ] { size_ += slot.as_array().add_sorted( low_parts() ); } );
                return;
            }
            size_ += detail::container_add_sorted_keys( slot, keys, low_parts );
            promote_if_needed( slot );
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::remove_many_sorted( std::span<key_type const> const sorted_values ) noexcept( detail::allocation_failure_terminates ) {
    assert( std::ranges::is_sorted( sorted_values ) );
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this, sorted_values ] { return !holds_any( sorted_values ); } ) ) {
            return;
        }
    }
    for_each_chunk_group( sorted_values, [ & ]( chunk_type const chunk, std::span<key_type const> const keys, auto const low_parts ) {
        auto const at{ chunks_.lower_bound( chunk ) };
        if ( at == chunks_.end() || chunks_.key( at ) != chunk ) {
            return;
        }
        auto & slot{ chunks_.slot( at ) };
        size_ -= static_cast<size_type>( detail::container_remove_sorted_keys( slot, keys, low_parts, array_to_bitset_threshold ) );
        if ( detail::container_size( slot ) == 0 ) {
            chunks_.erase( at );
        } else if ( !slot.holds_run() || !uses_default_container_set ) {
            // A run slot that only lost values already has the smallest form, whichever the policy.
            slot = optimize_container_for_policy( std::move( slot ) );
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::add_sorted_many( std::span<key_type const> const sorted_values, std::uint16_t const bitset_threshold ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( std::ranges::is_sorted( sorted_values ) );
    assert( bitset_threshold <= array_to_bitset_threshold );
    if ( sorted_values.empty() ) {
        return;
    }
    settle_counts();
    // Chunks past the last one held are appended, each built in its final form; values reaching back into the
    // chunks held are merged into them.
    // [croaring-ref] deps/croaring/src/roaring_array.c:ra_append
    if ( !chunks_.empty() && layout_type::chunk_key( sorted_values.front() ) <= chunks_.key( chunks_.last() ) ) {
        add_many_sorted( sorted_values );
        return;
    }

    // Appending writes the table: a shared one is made this bitmap's own first.
    if constexpr ( table_sharing ) {
        unshare();
    }
    auto const end{ sorted_values.end() };
    auto group{ sorted_values.begin() };
    while ( group != end ) {
        auto const chunk{ layout_type::chunk_key( *group ) };
        // The end of the chunk's values, looked for sixteen values at a time: whether any of the sixteen lies in
        // another chunk takes no branch a value, and compiles to vector compares. The walk finishes the last ones.
        // g++ 16 may vectorize the outer loop too and load a whole aligned block of up to 1024 bytes, past `end`:
        // the block starts inside the range, so it stays in one page, and what lies past `end` can only end the vector
        // loop early (the strides are then redone with the bounds check). memcheck reports these loads.
        constexpr std::size_t stride{ 16 };
        auto walk{ group };
        while ( static_cast<std::size_t>( end - walk ) >= stride ) {
            auto other{ decltype( chunk ){ 0 } };
            for ( std::size_t i{ 0 }; i < stride; ++i ) {
                other |= static_cast<decltype( chunk )>( layout_type::chunk_key( walk[ i ] ) ^ chunk );
            }
            if ( other != 0 ) {
                break;
            }
            walk += stride;
        }
        auto const group_end{ std::find_if( walk, end, [ chunk ]( key_type const value ) { return layout_type::chunk_key( value ) != chunk; } ) };
        auto container{ make_policy_container_from_sorted_keys( { group, group_end }, bitset_threshold ) };
        auto const count{ static_cast<size_type>( container.cardinality() ) };
        chunks_.push_back( chunk, std::move( container ) );   // counted once it is in: an append that fails adds nothing
        size_ += count;
        group = group_end;
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::add_closed_range( key_type const begin_value, key_type const end_value ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    apply_closed_range_operation( begin_value, end_value, detail::range_operation::add );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::remove_closed_range( key_type const begin_value, key_type const end_value ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    apply_closed_range_operation( begin_value, end_value, detail::range_operation::remove );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::flip_closed_range( key_type const begin_value, key_type const end_value ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    apply_closed_range_operation( begin_value, end_value, detail::range_operation::flip );
}

FRSR_ROARING_BITMAP_TEMPLATE
std::size_t FRSR_ROARING_BITMAP::to_array_into( std::span<key_type> const out ) const {
    assert( out.size() >= size_ );
    auto * out_cursor{ out.data() };
    auto * const end{ out.data() + out.size() };
    FRSR_ROARING_LOOP_ALIGN for ( auto at{ chunks_.begin() }; at != chunks_.end(); ++at ) {
        out_cursor = detail::container_decode_into( chunks_.slot( at ), chunks_.key( at ), out_cursor, end );
    }
    return static_cast<std::size_t>( out_cursor - out.data() );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::to_vector() const -> detail::heap_vector<key_type> {
    detail::heap_vector<key_type> result;
    detail::resize_uninitialized( result, detail::vector_size<typename detail::heap_vector<key_type>::size_type>( size() ) );
    [[maybe_unused]] auto const written{ to_array_into( { result.data(), result.size() } ) };
    assert( written == size_ );
    return result;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::union_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( &scratch != this && &scratch != &other );
    if ( this == &other ) {
        scratch = *this;
        return;
    }

    scratch.clear_keep_capacity_in_place();
    scratch.chunks_.reserve( chunks_.size() + other.chunks_.size() );
    detail::small_array_values<low_type> array_union_scratch;
#if FRSR_ROARING_COMBINE_STATS
    detail::combine_stats().record_call( chunks_.size(), other.chunks_.size() );
#endif

    auto left{ chunks_.begin() };
    auto right{ other.chunks_.begin() };
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            auto const & left_container{ chunks_.slot( left ) };
            if ( auto const count{ detail::container_size( left_container ) }; count != 0 ) {
                scratch.chunks_.push_back( left_key, left_container );
                scratch.size_ += count;
            }
            ++left;
        } else if ( right_key < left_key ) {
            auto const & right_container{ other.chunks_.slot( right ) };
            if ( auto const count{ detail::container_size( right_container ) }; count != 0 ) {
                scratch.chunks_.push_back( right_key, right_container );
                scratch.size_ += count;
            }
            ++right;
        } else {
            auto const & left_container { chunks_.slot( left ) };
            auto const & right_container{ other.chunks_.slot( right ) };
#if FRSR_ROARING_COMBINE_STATS
            detail::combine_stats().record_pair( left_container, right_container, detail::set_operation::bit_or );
#endif
            if ( left_container.holds_array() && right_container.holds_array() ) {
                auto container{ make_array_union_container_reusing(
                    scratch.chunks_,
                    left_container.as_array(),
                    right_container.as_array(),
                    array_union_scratch
                ) };
                auto const count{ static_cast<size_type>( detail::container_size( container ) ) };
                scratch.chunks_.push_back( left_key, std::move( container ) );
                scratch.size_ += count;
                ++left;
                ++right;
                continue;
            }
            if ( left_container.holds_bitset() && right_container.holds_bitset() ) {
                auto container{ combine_bitset_bitset_for_policy(
                    left_container.as_bitset(),
                    right_container.as_bitset(),
                    detail::set_operation::bit_or,
                    scratch.chunks_.take_retired( detail::container_kind::bitset )
                ) };
                auto const count{ static_cast<size_type>( detail::container_size( container ) ) };
                scratch.chunks_.push_back( left_key, std::move( container ) );
                scratch.size_ += count;
                ++left;
                ++right;
                continue;
            }
            auto container{ combine_containers_for_policy(
                left_container,
                right_container,
                detail::set_operation::bit_or
            ) };
            auto const count{ static_cast<size_type>( detail::container_size( container ) ) };
            scratch.chunks_.push_back( left_key, std::move( container ) );
            scratch.size_ += count;
            ++left;
            ++right;
        }
    }

    while ( left != chunks_.end() ) {
        auto const & left_container{ chunks_.slot( left ) };
        if ( auto const count{ detail::container_size( left_container ) }; count != 0 ) {
            scratch.chunks_.push_back( chunks_.key( left ), left_container );
            scratch.size_ += count;
        }
        ++left;
    }
    while ( right != other.chunks_.end() ) {
        auto const & right_container{ other.chunks_.slot( right ) };
        if ( auto const count{ detail::container_size( right_container ) }; count != 0 ) {
            scratch.chunks_.push_back( other.chunks_.key( right ), right_container );
            scratch.size_ += count;
        }
        ++right;
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::difference_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates ) {
    difference_into_as<detail::difference_form::reference>( other, scratch );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::difference_into_keeping_runs( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates ) {
    difference_into_as<detail::difference_form::keep_runs>( other, scratch );
}

FRSR_ROARING_BITMAP_TEMPLATE
template <detail::difference_form Form>
void FRSR_ROARING_BITMAP::difference_into_as( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( &scratch != this && &scratch != &other );
    if ( this == &other ) {
        scratch.clear_keep_capacity();
        return;
    }


    scratch.clear_keep_capacity();
    scratch.chunks_.reserve( chunks_.size() );

    // A result of a pair that may be a bitset is demoted when an array can hold it (the rule of combine()'s emit),
    // then kept unless empty. The array-left arms build arrays directly.
    auto const push_result{ [ &scratch ]( auto const key, handle_type && container ) {
        demote_sparse_bitset( container, scratch.chunks_ );
        if ( auto const count{ detail::container_size( container ) }; count != 0 ) {
            scratch.chunks_.push_back( key, std::move( container ) );
            scratch.size_ += count;
        }
    } };

    // The arms with an array on the left write their result straight into a new array. The payload of a result that turns
    // out empty is kept for the next pair, so a run of pairs that leave nothing allocates once (see fits_result()).
    handle_type spare;
    auto const push_array_result{ [ &scratch, &spare ]( chunk_type const key, std::uint32_t const left_count, auto const & write_values ) {
        bool const spare_fits{ spare.spilled() && detail::fits_result( spare, left_count ) };   // both kernels ask for the left array's length
        handle_type container{ spare_fits ? std::move( spare ) : scratch.chunks_.take_retired( detail::container_kind::array ) };
        auto array{ detail::as_array_already_private( container ) };
        write_values( array.values );
        if ( array.values.empty() ) {
            spare = std::move( container );
            return;
        }
        array.sync_header();
        auto const count{ static_cast<size_type>( array.values.size() ) };
        scratch.chunks_.push_back( key, std::move( container ) );
        scratch.size_ += count;
    } };

    auto left{ chunks_.begin() };
    auto right{ other.chunks_.begin() };
    while ( left != chunks_.end() ) {
        auto const left_key{ chunks_.key( left ) };
        while ( right != other.chunks_.end() && other.chunks_.key( right ) < left_key ) {
            ++right;
        }

        if ( right == other.chunks_.end() || left_key < other.chunks_.key( right ) ) {
            auto const & left_container{ chunks_.slot( left ) };
            if ( auto const count{ detail::container_size( left_container ) }; count != 0 ) {
                scratch.chunks_.push_back( left_key, left_container );
                scratch.size_ += count;
            }
        } else {
            auto const & left_container { chunks_.slot( left ) };
            auto const & right_container{ other.chunks_.slot( right ) };
            if ( left_container.holds_array() && right_container.holds_array() ) {
                // Difference directly into the result array's storage: a\b ⊆ a is
                // always an array (|result| ≤ |a| < bitset threshold), so skip the
                // scratch buffer and the scratch→container copy (see intersect_into).
                push_array_result( left_key, static_cast<std::uint32_t>( left_container.count() ), [ & ]( auto & values ) {
                    detail::difference_array_array_to_vector<layout_type>( left_container.as_array(), right_container.as_array(), values );
                } );
                ++left;
                continue;
            }
            if ( left_container.holds_bitset() && right_container.holds_bitset() ) {
                push_result( left_key, combine_bitset_bitset_for_policy(
                    left_container.as_bitset(),
                    right_container.as_bitset(),
                    detail::set_operation::bit_andnot,
                    scratch.chunks_.take_retired( detail::container_kind::bitset )
                ) );
                ++left;
                continue;
            }
            if ( left_container.holds_array() && right_container.holds_bitset() ) {
                // array\bitset: result ⊆ array ⇒ write straight into the result array
                // (same D2a direct-fill as materializing array∩bitset
                // in combine). Without this arm every mixed pair fell through to
                // combine_containers_for_policy's visit/scratch path.
                push_array_result( left_key, static_cast<std::uint32_t>( left_container.count() ), [ & ]( auto & values ) {
                    detail::filter_array_bitset_into<layout_type>( left_container.as_array(), right_container.as_bitset(), false, values );
                } );
                ++left;
                continue;
            }
            push_result( left_key, combine_containers_for_policy<Form>(
                left_container,
                right_container,
                detail::set_operation::bit_andnot
            ) );
        }
        ++left;
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::union_same_key( detail::chunk_store<layout_type, CowPolicy> & store, handle_type & left_container, handle_type const & right_container, bool const lazy, detail::small_array_values<low_type> & array_union_scratch ) {
    bool const mutate_left{ left_container.payload_is_unshared() };
    if ( left_container.holds_array() && right_container.holds_array() ) {
        auto const left_count { static_cast<std::size_t>( left_container .count() ) };
        auto const right_count{ static_cast<std::size_t>( right_container.count() ) };
        bool const into_new_payload{ mutate_left && left_count + right_count >= detail::grown_union_new_payload_min_total && left_container.as_array().values.capacity() < left_count + right_count };
        if ( mutate_left && !into_new_payload ) {
            if ( may_fail_past_array_limit( left_container, right_count ) ) [[unlikely]] {
                merge_past_array_limit( left_container, [ & ] { detail::union_array_array_inplace<layout_type>( left_container.as_array(), right_container.as_array() ); } );
            } else {
                detail::union_array_array_inplace<layout_type>( left_container.as_array(), right_container.as_array() );
                left_container = make_fast_container( std::move( left_container ) );
            }
        } else {
            left_container = make_array_union_container_reusing(
                store,
                std::as_const( left_container ).as_array(),
                right_container.as_array(),
                array_union_scratch
            );
        }
        return;
    }
    if ( left_container.holds_bitset() && right_container.holds_bitset() ) {
        if ( !mutate_left ) {
            // A saturated left is the result, shared as it is: the O(1) analog of the
            // in-place arm's full-bitset shortcut.
            if ( left_container.cardinality() != layout_type::word_count * 64U ) {
                left_container = combine_bitset_bitset_for_policy(
                    std::as_const( left_container ).as_bitset(),
                    right_container.as_bitset(),
                    detail::set_operation::bit_or,
                    store.take_retired( detail::container_kind::bitset )
                );
            }
            return;
        }
        auto left_bitset{ left_container.as_bitset() };
        if ( lazy ) {
            detail::or_bitset_bitset_inplace_lazy<layout_type>( left_bitset, right_container.as_bitset() );
        } else {
            detail::combine_bitset_bitset_inplace<layout_type>( left_bitset, right_container.as_bitset(), detail::set_operation::bit_or );
        }
        return;
    }
    // An array into an unshared bitset: set its bits in place and count the new ones, as CRoaring's
    // bitset_container_ior does, rather than materializing a copy of the 8 KB bitset.
    // [croaring-ref] deps/croaring/src/containers/containers.c:container_ior (BITSET_CONTAINER x ARRAY_CONTAINER)
    if ( !lazy && mutate_left && left_container.holds_bitset() && right_container.holds_array() ) {
        auto left_bitset{ left_container.as_bitset() };
        detail::or_array_into_bitset_inplace<false, layout_type>( left_bitset, right_container.as_array() );
        return;
    }
    // Runs into an unshared bitset: set their bits in place, as CRoaring's run_bitset_container_union does.
    if ( !lazy && mutate_left && left_container.holds_bitset() && right_container.holds_run() ) {
        detail::apply_runs_to_bitset_inplace<true, layout_type>( left_container.as_bitset(), right_container.as_run() );
        return;
    }
    // Same-key mixed array/bitset in the lazy bulk-union path: accumulate
    // into a bitset in place, mirroring CRoaring's LAZY_OR_BITSET_CONVERSION
    // (roaring.c:roaring_bitmap_lazy_or_inplace). Promote the accumulator
    // (left) to a bitset if it is still an array, then OR the operand into
    // its existing 8 KB block: no 8 KB copy, no fresh allocation, no
    // popcount (repaired once at the end), unlike combine_containers_for_policy.
    // Eager (operator|=) and run-typed operands fall through to the general
    // path below, which preserves their sparse-result down-conversion.
    if ( lazy ) {
        auto const left_is_bitset { left_container.holds_bitset()  };
        auto const left_is_array  { left_container.holds_array()   };
        auto const right_is_bitset{ right_container.holds_bitset() };
        auto const right_is_array { right_container.holds_array()  };
        if ( ( left_is_bitset || left_is_array ) && ( right_is_bitset || right_is_array ) ) {
            if ( !left_is_bitset ) {
                // std::as_const avoids an unneeded write-barrier clone under a
                // refcounted CowPolicy: left_container is about to be wholly
                // replaced below, so any clone the mutable as_array() would
                // trigger is discarded immediately.
                auto const values{ std::as_const( left_container ).as_array().values };
                left_container = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
            }
            auto left_bitset{ left_container.as_bitset() };
            if ( right_is_bitset ) {
                detail::or_bitset_bitset_inplace_lazy<layout_type>( left_bitset, right_container.as_bitset() );
            } else {
                detail::or_array_into_bitset_inplace<true, layout_type>( left_bitset, right_container.as_array() );
            }
            return;
        }
    }
    left_container = combine_containers_for_policy( left_container, right_container, detail::set_operation::bit_or );
}

FRSR_ROARING_BITMAP_TEMPLATE
template <bool Lazy>
auto FRSR_ROARING_BITMAP::union_few( bitmap const & other ) -> bitmap & {
    if constexpr ( table_sharing ) {
        unshare();
    }
    constexpr bool lazy{ Lazy };
    detail::small_array_values<low_type> array_union_scratch;
    std::size_t added{ 0 };
    std::size_t added_size{ 0 };
    // A union that an allocation failure stops leaves every container holding at least what it held (and the table
    // without the absent chunks): the count is taken anew (a lazy union keeps none).
    detail::failure_guard recount{ [ this ]() noexcept {
        if ( !lazy ) {
            repair_cardinality();
        }
    } };
    auto at{ chunks_.begin() };
    for ( auto right{ other.chunks_.begin() }; right != other.chunks_.end(); ++right ) {
        auto const key{ other.chunks_.key( right ) };
        at = chunks_.lower_bound( key, at );
        auto const & right_container{ other.chunks_.slot( right ) };
        if ( at == chunks_.end() || chunks_.key( at ) != key ) {
            if ( auto const right_size{ detail::container_size( right_container ) }; right_size != 0 ) {
                ++added;
                added_size += right_size;
            }
            continue;
        }
        auto & left_container{ chunks_.slot( at ) };
        if ( !lazy ) {
            size_ -= detail::container_size( left_container );
        }
        union_same_key( chunks_, left_container, right_container, lazy, array_union_scratch );
        if ( !lazy ) {
            size_ += detail::container_size( left_container );
        }
    }
    if ( added != 0 ) {
        chunks_.insert_absent_from( other.chunks_, added, []( handle_type const & container ) noexcept { return detail::container_size( container ) != 0; } );
        size_ += added_size;
    }
    recount.dismiss();
    return *this;
}

FRSR_ROARING_BITMAP_TEMPLATE
template <bool Lazy>
auto FRSR_ROARING_BITMAP::union_merge( bitmap const & other ) -> bitmap & {
    if constexpr ( table_sharing ) {
        unshare();
    }
    constexpr bool lazy{ Lazy };
    // A key-by-key insertion costs a search of this table per key of the other (about log2 of its size, a tenth
    // of it or less); the single merge pass costs a move of every entry of this table. The searches win until the
    // other holds about an eighth of the keys of this table.
    if ( std::uint64_t{ other.chunks_.size() } * 8 < chunks_.size() ) {
        return union_few<lazy>( other );
    }
    detail::small_array_values<low_type> array_union_scratch;
#if FRSR_ROARING_COMBINE_STATS
    detail::combine_stats().record_call( chunks_.size(), other.chunks_.size() );
#endif
    // A union that an allocation failure stops leaves every container holding at least what it held: the count is
    // taken anew (a lazy union keeps none).
    detail::failure_guard recount{ [ this ]() noexcept {
        if ( !lazy ) {
            repair_cardinality();
        }
    } };

    // Walk both tables with the containers of shared keys united in place. The table is
    // rebuilt only from the first key the other bitmap holds and this one lacks; while none
    // is met, nothing here moves (`size_` is kept current as the walk goes).
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_or_inplace
    auto left{ chunks_.begin() };
    auto right{ other.chunks_.begin() };
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            ++left;
        } else if ( right_key < left_key ) {
            break;
        } else {
            auto       & left_container { chunks_.slot( left ) };
            auto const & right_container{ other.chunks_.slot( right ) };
#if FRSR_ROARING_COMBINE_STATS
            detail::combine_stats().record_pair( left_container, right_container, detail::set_operation::bit_or );
#endif
            if ( !lazy ) {
                size_ -= detail::container_size( left_container );
            }
            union_same_key( chunks_, left_container, right_container, lazy, array_union_scratch );
            if ( !lazy ) {
                size_ += detail::container_size( left_container );
            }
            ++left;
            ++right;
        }
    }
    if ( right == other.chunks_.end() ) {
        recount.dismiss();
        return *this;
    }

    // The rest of the other bitmap is merged into the rest of this table (or appended to it). An allocation failure
    // puts the entries already moved to the merged table back where they were (the ones whose key this table holds:
    // the copies of the other's containers are dropped).
    detail::chunk_store<layout_type, CowPolicy> merged;
    detail::failure_guard put_back{ [ & ]() noexcept {
        auto to{ chunks_.begin() };
        for ( auto from{ merged.begin() }; from != merged.end(); ++from ) {
            auto const key{ merged.key( from ) };
            to = chunks_.lower_bound( key, to );
            if ( to != chunks_.end() && chunks_.key( to ) == key ) {
                chunks_.slot( to ) = std::move( merged.slot( from ) );
            }
        }
    } };
    merged.reserve( chunks_.size() + other.chunks_.size() );
    for ( auto kept{ chunks_.begin() }; kept != left; ++kept ) {
        merged.push_back( chunks_.key( kept ), std::move( chunks_.slot( kept ) ) );
    }
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            merged.push_back( left_key, std::move( chunks_.slot( left ) ) );
            ++left;
        } else if ( right_key < left_key ) {
            auto const & right_container{ other.chunks_.slot( right ) };
            if ( detail::container_size( right_container ) != 0 ) {
                if ( !lazy ) {
                    size_ += detail::container_size( right_container );
                }
                merged.push_back( right_key, right_container );
            }
            ++right;
        } else {
            auto       & left_container { chunks_.slot( left ) };
            auto const & right_container{ other.chunks_.slot( right ) };
#if FRSR_ROARING_COMBINE_STATS
            detail::combine_stats().record_pair( left_container, right_container, detail::set_operation::bit_or );
#endif
            if ( !lazy ) {
                size_ -= detail::container_size( left_container );
            }
            union_same_key( merged, left_container, right_container, lazy, array_union_scratch );
            if ( !lazy ) {
                size_ += detail::container_size( left_container );
            }
            merged.push_back( left_key, std::move( left_container ) );
            ++left;
            ++right;
        }
    }

    while ( left != chunks_.end() ) {
        merged.push_back( chunks_.key( left ), std::move( chunks_.slot( left ) ) );
        ++left;
    }
    while ( right != other.chunks_.end() ) {
        auto const & right_container{ other.chunks_.slot( right ) };
        if ( detail::container_size( right_container ) != 0 ) {
            if ( !lazy ) {
                size_ += detail::container_size( right_container );
            }
            merged.push_back( other.chunks_.key( right ), right_container );
        }
        ++right;
    }
    put_back.dismiss();
    recount.dismiss();

    chunks_ = std::move( merged );
    return *this;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::repair_cardinality() noexcept( !table_sharing || detail::allocation_failure_terminates ) {
    // Only a lazy fold leaves counts to repair; a copy taken in the middle of one shares the table, which the repair then
    // makes this bitmap's own (that allocates, so this may fail as any change of the bitmap may).
    if constexpr ( table_sharing ) {
        unshare();
    }
    size_ = 0;
    for ( auto & slot : chunks_.slots() ) {
        settle_bitset_cardinality( slot );
        size_ += detail::container_size( slot );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::settle_bitset_cardinality( handle_type & slot ) noexcept {
    if ( slot.holds_bitset() && !slot.cardinality_valid() ) {
        auto bitset{ slot.as_bitset() };
        auto const & words{ bitset.words.as_array() };
        bitset.cardinality = static_cast<std::uint32_t>( detail::popcount_words( words.data(), words.size() ) );
        bitset.mark_endpoints_stale();
    }
}

// The state of one pass of the in-place or materializing merge walk of combine(), and what it does with a pair of chunks
// that hold the same key. The walk itself (the cursors, the keys, the chunks only one side holds) stays in combine() with
// its cursors in registers; a matched pair is handed to pair(), which picks the arm for the kinds of the two containers.
// Every arm is a function of its own that takes what it reads and writes as arguments, so that the walk's frame holds
// the state of none of them.
FRSR_ROARING_BITMAP_TEMPLATE
template <detail::set_operation Op, bool InPlace, detail::difference_form Form>
class FRSR_ROARING_BITMAP::combine_walk {
public:
    using cursor = typename chunk_store_type::cursor;

    static constexpr auto op                 { Op };
    static constexpr auto in_place           { InPlace };
    static constexpr auto keep_unmatched_left{ Op == detail::set_operation::bit_andnot };
    // Only the intersection opens results that come out empty one after another: the difference in place opens one for
    // a shared left payload only.
    static constexpr auto keeps_empty_results{ Op == detail::set_operation::bit_and };

    // `result` is the bitmap the combined containers go to: `self` when the walk rewrites it in place.
    combine_walk( bitmap & self, bitmap & result ) : rewrite{ self.chunks_ }, result_{ &result } {}
    combine_walk( combine_walk const & ) = delete;
    ~combine_walk() {
        if constexpr ( keeps_empty_results ) {
            if ( empty_result_ != nullptr ) { free_empty_result(); }
        }
    }

    // The in-place rewrite of the walked bitmap's own table (see chunk_store::rewriter).
    typename chunk_store_type::template rewriter<op == detail::set_operation::bit_and> rewrite;

    // Combines the pair of containers that hold the key `left_key`: `left_container` is the walked bitmap's, at `left`.
    // One arm for each pair of container kinds, chosen by a switch on the pair as the reference does; each arm is a function
    // of its own, so that the walk's frame holds none of their state (the array-by-array arm is taken inline by the materializing
    // walk, see arm()). A pair that no arm is written for is built by generic().
    void pair( cursor const left, chunk_type const left_key, handle_type & left_container, handle_type const & right_container ) {
        if constexpr ( in_place && keep_unmatched_left ) {
            result_->size_ -= detail::container_size( left_container );
        }
#if FRSR_ROARING_COMBINE_STATS
        detail::combine_stats().record_pair( left_container, right_container, op );
#endif
        // A shared left payload is never mutated in place: cloning it only to
        // overwrite the clone costs a full payload copy on top of the kernel,
        // where computing straight into a fresh result costs the kernel alone.
        // So the in-place kernels run only when we are the sole holder,
        // and a shared left container takes the materializing arm for its pair —
        // emitted into our own table exactly as the materializing arms already
        // do in in-place mode. This is the rule CRoaring applies to a
        // SHARED_CONTAINER_TYPE operand (container_and rather than container_iand).
        bool const mutate_left{ in_place && left_container.payload_is_unshared() };
        using detail::container_kind;
        constexpr auto pair_of{ []( container_kind const left_kind, container_kind const right_kind ) constexpr noexcept {
            return static_cast<unsigned>( left_kind ) * 3U + static_cast<unsigned>( right_kind );
        } };
        switch ( pair_of( left_container.kind(), right_container.kind() ) ) {
            case pair_of( container_kind::array, container_kind::array ):
                arm<&combine_walk::array_array>( left, left_key, left_container, right_container, mutate_left );
                return;
            case pair_of( container_kind::bitset, container_kind::bitset ):
                bitset_bitset( left, left_key, left_container, right_container, mutate_left );
                return;
            case pair_of( container_kind::array, container_kind::bitset ):
                if ( mutate_left ) {
                    array_bitset_filter_inplace( left, left_container, right_container );
                } else {
                    array_bitset_into( left_key, left_container, right_container );
                }
                return;
            case pair_of( container_kind::bitset, container_kind::array ):
                if constexpr ( op == detail::set_operation::bit_and ) {
                    array_bitset_into( left_key, right_container, left_container );
                    return;
                } else if ( mutate_left ) {
                    bitset_minus_array_inplace( left, left_container, right_container );
                    return;
                }
                break;
            case pair_of( container_kind::array, container_kind::run ):
                if ( mutate_left ) {
                    array_run_filter_inplace( left, left_container, right_container );
                    return;
                }
                if constexpr ( op == detail::set_operation::bit_and ) {
                    array_run_into( left_key, left_container, right_container );
                    return;
                }
                break;
            case pair_of( container_kind::run, container_kind::array ):
                if constexpr ( op == detail::set_operation::bit_and ) {
                    array_run_into( left_key, right_container, left_container );
                    return;
                }
                break;
            case pair_of( container_kind::run, container_kind::run ):
                if constexpr ( op == detail::set_operation::bit_and ) {
                    run_run( left_key, left_container, right_container );
                    return;
                }
                break;
            case pair_of( container_kind::bitset, container_kind::run ):
                if constexpr ( op == detail::set_operation::bit_and ) {
                    bitset_and_run( left, left_key, left_container, right_container, mutate_left );
                    return;
                } else if ( mutate_left ) {
                    bitset_minus_run_inplace( left, left_container, right_container );
                    return;
                }
                break;
            case pair_of( container_kind::run, container_kind::bitset ):
                if constexpr ( op == detail::set_operation::bit_and ) {
                    run_bitset_and( left_key, left_container, right_container );
                    return;
                }
                break;
        }
        generic( left_key, left_container, right_container );
    }

private:
    // The walk's one rule for the kind of a result: a difference leaves no bitset
    // an array can hold (the reference's rule — its andnot kernels return an
    // array below the limit), demoted spine-side so the vacated payload is
    // retired for take_retired reuse. An intersection's bitsets are NOT demoted
    // (measured): the in-place fold walk is where the run-heavy witness's
    // AND-fold accumulator lives — demoting it to array cost ~12% regardless of
    // threshold or run∩bitset exemption (the demoted accumulator loses the dense
    // arms for every subsequent fold pair). Subtraction traffic is not
    // fold-accumulator traffic. emit() applies it to every result it stores;
    // an arm that changes the left container where it lies applies it before
    // keeping the slot.
    void settle( handle_type & container ) {
        if constexpr ( op == detail::set_operation::bit_andnot ) {
            demote_sparse_bitset( container, result_->chunks_ );
        }
    }

    // Store a finished result container for the current left_key. In-place mode
    // rewrites the already-consumed prefix of our own chunk table; materializing
    // mode appends to the (pre-reserved) destination.
    void emit( chunk_type const key, handle_type && container, size_type const count ) {
        clear_next_slot();
        store( key, std::move( container ), count );
    }

    // The part of emit() after clear_next_slot(), for an arm that has called that itself.
    void store( chunk_type const key, handle_type && container, size_type const count ) {
        settle( container );
#if FRSR_ROARING_COMBINE_STATS
        detail::combine_stats().record_result( container );
#endif
        if ( in_place ) {
            // An intersection retires (rather than frees) the consumed slot
            // being overwritten: its payload becomes the next pair's / next
            // call's result buffer via take_retired (scratch-reuse path).
            rewrite.put( key, std::move( container ) );
        } else {
            result_->chunks_.push_back( key, std::move( container ) );
        }
        result_->size_ += count;   // counted once it is in: an append that fails adds nothing
    }

    // A result container an arm fills itself (rather than receiving one by
    // value from a helper) is built where it can stay. Materializing mode builds
    // it in the destination's next slot — intersect_into reserved one per
    // possible match — and commits it where it lies. In-place mode cannot: its
    // destination slot may be the very operand the kernel is reading, so it
    // builds in `staged_` and emit() moves the finished result into the
    // rewritten prefix. An opened slot stays put until committed, since nothing
    // appends to the destination's live table in between (retire() and
    // demote_sparse_bitset() push only to its retired table). `staged_` is bare
    // storage: each opened result constructs a handle in it, and none is ever
    // destroyed there (a committed result is moved out, and the payload of an
    // abandoned one is freed or used again), which keeps a handle construction
    // and destruction off every call that opens no result.
    //
    // An intersection keeps the payload of an array result that turns out empty for the next one it opens, so that
    // arrays with nothing in common, chunk after chunk, cost one allocation and not one each.
    union staged_storage {
        handle_type handle;
        staged_storage() noexcept {}
        ~staged_storage() {}
    };

    // Owns the result under construction until commit_result() hands it on.
    // Leaving scope uncommitted (an empty result, or a kernel whose payload
    // growth threw) frees its payload, or, in a walk that keeps empty results,
    // leaves it where it lies as `empty_result_`. The walk frees that one when it
    // ends at the latest: no payload is left in a slot past the destination's
    // size, nor in `staged_`.
    struct result_under_construction {
        combine_walk * walk;
        handle_type *  handle;
        result_under_construction( combine_walk & owner, handle_type & result ) noexcept : walk{ &owner }, handle{ &result } {}
        result_under_construction( result_under_construction const & ) = delete;
        ~result_under_construction() noexcept {
            if ( handle == nullptr ) { return; }
            if constexpr ( keeps_empty_results ) { walk->empty_result_ = handle; } else { *handle = handle_type{}; }
        }
    };

    [[ gnu::noinline ]] void free_empty_result() noexcept { *std::exchange( empty_result_, nullptr ) = handle_type{}; }

    // Frees the payload of an empty result that lies in the destination's next slot, which another container is about
    // to be written to.
    [[ gnu::always_inline ]] void clear_next_slot() noexcept {
        if constexpr ( keeps_empty_results && !in_place ) {
            if ( empty_result_ != nullptr ) { free_empty_result(); }
        }
    }

    // Makes the empty result an empty array with the payload it has, if that is an array's and fits a result whose
    // kernel asks for room for `room` elements (see fits_result()); frees the payload otherwise.
    [[ nodiscard, gnu::noinline ]] bool reuse_empty_result( std::uint32_t const room ) noexcept {
        if ( !empty_result_->spilled() || !empty_result_->holds_array() || !detail::fits_result( *empty_result_, room ) ) {
            free_empty_result();
            return false;
        }
        std::exchange( empty_result_, nullptr )->reset_for_array_reuse();
        return true;
    }

    // Where the next result is built (see staged_storage).
    [[nodiscard]] handle_type * result_place() {
        return in_place ? &staged_.handle : result_->chunks_.open_back();
    }

    // An empty array for a result whose kernel asks for room for `room()` elements: one with the payload of the empty
    // result before it, else one with a retired payload, else one with none. Its payload, if it has one, is its own.
    template <typename Room>
    [[ nodiscard, gnu::always_inline ]] result_under_construction open_array_result( Room const & room ) {
        auto * const place{ result_place() };
        if constexpr ( keeps_empty_results ) {
            if ( empty_result_ != nullptr ) {
                assert( empty_result_ == place );   // nothing went into its place since
                if ( reuse_empty_result( room() ) ) { return { *this, *place }; }
            }
        }
        return { *this, result_->chunks_.take_retired_into( place, detail::container_kind::array ) };
    }

    // An empty run container. It starts with no payload: the pool parks those of arrays and bitsets only.
    [[ nodiscard, gnu::always_inline ]] result_under_construction open_run_result() {
        if constexpr ( keeps_empty_results ) {
            if ( empty_result_ != nullptr ) { free_empty_result(); }
        }
        return { *this, *std::construct_at( result_place(), handle_type::make_run() ) };
    }

    void commit_result( chunk_type const key, result_under_construction & result, size_type const count ) {
        if ( in_place ) {
            emit( key, std::move( *result.handle ), count );
        } else {
#if FRSR_ROARING_COMBINE_STATS
            detail::combine_stats().record_result( *result.handle );
#endif
            result_->size_ += count;
            result_->chunks_.commit_back( key );
        }
        result.handle = nullptr;
    }

    // How the walk reaches an arm that is most of the work of a pair and is short enough to sit in the walk's own
    // frame. The materializing walk meets many pairs in a call and takes the arm inline: a call to it per pair would
    // add its prologue and epilogue to every pair. The in-place walk is often one pair in a call, and a call to the arm
    // keeps the arm's registers and locals out of the walk's frame, which every call of the walk then pays for.
    template <auto Arm, typename... Args>
    void arm( Args &&... args ) {
        if constexpr ( in_place ) {
            outlined<Arm>( std::forward<Args>( args )... );
        } else {
            ( this->*Arm )( std::forward<Args>( args )... );
        }
    }
    template <auto Arm, typename... Args>
    [[ gnu::noinline ]] void outlined( Args &&... args ) {
        ( this->*Arm )( std::forward<Args>( args )... );
    }

    [[ gnu::noinline ]] void run_run( chunk_type const left_key, handle_type & left_container, handle_type const & right_container ) {
        auto const & lhs{ std::as_const( left_container ) };
        // A full-domain side leaves the other: share its payload.
        if ( detail::container_is_known_full<layout_type, CowPolicy>( lhs ) ) {
            if ( auto const count{ static_cast<size_type>( detail::container_size( right_container ) ) }; count != 0 ) {
                emit( left_key, handle_type{ right_container }, count );
            }
            return;
        }
        if ( detail::container_is_known_full<layout_type, CowPolicy>( right_container ) ) {
            if ( auto const count{ static_cast<size_type>( detail::container_size( lhs ) ) }; count != 0 ) {
                emit( left_key, handle_type{ lhs }, count );
            }
            return;
        }
        intersect_runs( left_key, lhs, right_container );
    }

    // run_run() for two sides that are not full, a function of its own so that sharing a payload does not pay for its frame.
    [[ gnu::noinline ]] void intersect_runs( chunk_type const left_key, handle_type const & lhs, handle_type const & right_container ) {
        auto result{ open_run_result() };
        auto result_run{ result.handle->as_run() };
        auto const cardinality{ detail::intersect_run_run_into<layout_type>( lhs.as_run(), right_container.as_run(), result_run.runs ) };
        if ( cardinality == 0 ) {
            *std::exchange( result.handle, nullptr ) = handle_type{};   // the walk keeps the payloads of arrays only
            return;
        }
        auto const run_count{ result_run.runs.size() };
        auto const run_bytes{ run_count * sizeof( typename detail::run_container<layout_type>::run ) };
        auto const array_bytes{ cardinality * sizeof( typename layout_type::low_type ) };
        constexpr auto bitset_bytes{ layout_type::word_count * sizeof( std::uint64_t ) };
        if ( run_bytes <= array_bytes && !( cardinality >= array_to_bitset_threshold && bitset_bytes <= run_bytes ) ) {
            result.handle->set_cardinality( static_cast<std::uint32_t>( cardinality ) );
            result.handle->set_endpoints( result_run.runs.front().begin, result_run.runs.back().end );
            commit_result( left_key, result, static_cast<size_type>( cardinality ) );
            return;
        }
        // The runs are not the smallest form: the size decision the other run results
        // take, over the runs just written.
        detail::run_container<layout_type> merged;
        merged.runs.reserve( static_cast<std::uint32_t>( run_count ) );
        for ( auto const & current : std::as_const( result_run.runs ) ) { merged.runs.push_back( current ); }
        merged.cardinality = static_cast<typename detail::run_container<layout_type>::cardinality_type>( cardinality );
        *result.handle = handle_type{};
        result.handle = nullptr;  // the slot is free for the emit below
        emit( left_key, detail::make_container_from_runs<layout_type, CowPolicy>( std::move( merged ), array_to_bitset_threshold ), static_cast<size_type>( cardinality ) );
    }

    [[ gnu::noinline ]] void run_bitset_and( chunk_type const left_key, handle_type & left_container, handle_type const & right_container ) {
        auto const & run_side   { left_container.holds_run() ? std::as_const( left_container ) : right_container };
        auto const & bitset_side{ left_container.holds_run() ? right_container : std::as_const( left_container ) };
        auto container{ intersect_run_bitset_by_coverage( run_side, bitset_side, result_->chunks_ ) };
        if ( auto const container_count{ detail::container_size( container ) }; container_count != 0 ) {
            emit( left_key, std::move( container ), container_count );
        }
    }

    // The arms that change the left container where it lies are reached only when pair() has found its payload to be this bitmap's
    // alone, so they write it without the copy-on-write test.
    [[ gnu::noinline ]] void bitset_minus_array_inplace( cursor const left, handle_type & left_container, handle_type const & right_container ) {
        auto left_bitset{ detail::as_bitset_already_private( left_container ) };
        detail::difference_bitset_array_inplace<layout_type>( left_bitset, right_container.as_array() );
        if ( auto const count{ left_bitset.size() }; count != 0 ) {
            settle( left_container );
            result_->size_ += count;
            rewrite.keep( left );
        }
    }

    [[ gnu::noinline ]] void bitset_minus_run_inplace( cursor const left, handle_type & left_container, handle_type const & right_container ) {
        auto left_bitset{ detail::as_bitset_already_private( left_container ) };
        detail::apply_runs_to_bitset_inplace<false, layout_type>( left_bitset, right_container.as_run() );
        if ( auto const count{ left_bitset.size() }; count != 0 ) {
            settle( left_container );
            result_->size_ += count;
            rewrite.keep( left );
        }
    }

    [[ gnu::always_inline ]] void array_array( cursor const left, chunk_type const left_key, handle_type & left_container, handle_type const & right_container, bool const mutate_left ) {
        // The materializing arm below needs min(|la|,|ra|) + one SIMD vector of
        // result capacity. When the recycled scratch cannot hold that, it has to
        // GROW the payload — an allocation per pair, which at small container
        // cardinalities costs far more than the whole intersection. The in-place
        // kernel writes the result into the left slot's own payload, needs no
        // result buffer at all, and so is taken exactly in that case; when the
        // recycled buffer already fits, the materializing arm is the cheaper of
        // the two (it stores matches straight out instead of through the
        // overwrite-hazard staging the in-place kernel must use).
        // [croaring-ref] deps/croaring/src/array_util.c:intersect_vector16_inplace
        // The in-place kernel pays a fixed per-block staging overhead (it cannot
        // store matches straight into a payload it is still reading), so it only
        // repays the avoided allocation while the blocks are few: measured, it
        // wins by ~30% at 64-element operands and loses by ~30% at ~1000.
        auto const intersect_result_count{ std::min( left_container.count(), right_container.count() ) };
        if ( op == detail::set_operation::bit_and && mutate_left &&
             intersect_result_count <= detail::kInplaceIntersectMaxElements &&
             result_->chunks_.retired_capacity( detail::container_kind::array ) < intersect_result_count + 8U ) {
            detail::intersect_array_array_inplace<layout_type>( detail::as_array_already_private( left_container ), right_container.as_array() );
            if ( auto const count{ detail::container_size( left_container ) }; count != 0 ) {
                result_->size_ += count;
                rewrite.keep( left );
            }
        } else if ( op == detail::set_operation::bit_and ) {
            // Intersect directly into a fresh result array's storage: array∩array
            // is always an array (|result| ≤ min(|la|,|ra|) < bitset threshold).
            // A fresh handle is mandatory anyway — the SIMD kernels store full
            // vectors past the true count, so the result cannot alias the input —
            // and writing it inline skips the reusable-scratch buffer plus the
            // scratch→container copy (CRoaring likewise writes the result inline).
            // std::as_const avoids an unneeded write-barrier clone under a
            // refcounted CowPolicy. Seeding from a retired scratch slot makes
            // the inline write land in a reused payload (scratch-reuse path).
            auto result{ open_array_result( [ & ] { return detail::intersection_room<layout_type>( left_container.count(), right_container.count() ); } ) };
            auto result_array{ detail::as_array_already_private( *result.handle ) };
            detail::combine_array_array_into<layout_type>(
                std::as_const( left_container ).as_array(),
                right_container.as_array(),
                detail::set_operation::bit_and,
                result_array.values
            );
            if ( !result_array.values.empty() ) {
                result_array.sync_header();
                auto const count{ static_cast<size_type>( result_array.values.size() ) };
                commit_result( left_key, result, count );
            }
        } else if ( mutate_left ) {
            detail::difference_array_array_inplace<layout_type>( detail::as_array_already_private( left_container ), right_container.as_array() );
            if ( auto const count{ left_container.count() }; count != 0 ) {
                result_->size_ += count;
                rewrite.keep( left );
            }
        } else {
            // array \ array with a shared left payload: write the survivors into
            // a fresh handle (what difference_into does for every pair).
            auto result{ open_array_result( [ & ] { return left_container.count(); } ) };
            auto result_array{ detail::as_array_already_private( *result.handle ) };
            detail::difference_array_array_to_vector<layout_type>(
                std::as_const( left_container ).as_array(),
                right_container.as_array(),
                result_array.values
            );
            if ( !result_array.values.empty() ) {
                result_array.sync_header();
                auto const count{ static_cast<size_type>( result_array.values.size() ) };
                commit_result( left_key, result, count );
            }
        }
    }

    [[ gnu::noinline ]] void bitset_bitset( cursor const left, chunk_type const left_key, handle_type & left_container, handle_type const & right_container, bool const mutate_left ) {
        if ( mutate_left ) {
            auto left_bitset{ detail::as_bitset_already_private( left_container ) };
            detail::combine_bitset_bitset_inplace<layout_type>( left_bitset, right_container.as_bitset(), op );
            if ( auto const count{ left_bitset.size() }; count != 0 ) {
                if constexpr ( detail::kAndInplaceDemoteLimit != 0 ) {
                    if ( op == detail::set_operation::bit_and && count <= std::min<std::size_t>( detail::kAndInplaceDemoteLimit, array_to_bitset_threshold - 1 ) ) {
                        demote_bitset( left_container, result_->chunks_ );
                    }
                }
                settle( left_container );
                result_->size_ += count;
                rewrite.keep( left );
            }
        } else {
            clear_next_slot();   // here and not in emit(): the test takes less time before the kernel than after it
            // Direct-init (not assignment into a pre-declared handle): the prvalue
            // return is elided straight into `container`, halving the
            // copy_fields_from traffic vs move-assigning into an already-live handle.
            auto container{ [ & ]() -> handle_type {
                auto fused{ combine_bitset_bitset_for_policy(
                    std::as_const( left_container ).as_bitset(),
                    right_container.as_bitset(),
                    op,
                    result_->chunks_.take_retired( detail::container_kind::bitset )
                ) };
                // Opt-in (tuning.hpp): a result of few values becomes an array, from the words just written.
                if constexpr ( detail::kAndDemoteLimit != 0 ) {
                    if ( !in_place && op == detail::set_operation::bit_and && fused.holds_bitset() && fused.cardinality() <= std::min<std::size_t>( detail::kAndDemoteLimit, array_to_bitset_threshold - 1 ) ) {
                        demote_bitset( fused, result_->chunks_ );
                    }
                }
                return fused;
            }() };
            if ( auto const bitset_size{ detail::container_size( container ) }; bitset_size != 0 ) {
                store( left_key, std::move( container ), bitset_size );
            }
        }
    }

    // The two arms that filter our own array in place are short and are the common pairs of the in-place walks over
    // mixed containers, so they are left to the inliner: a call to either would be a visible part of the pair.
    void array_bitset_filter_inplace( cursor const left, handle_type & left_container, handle_type const & right_container ) {
        // In-place array∩bitset / array\bitset: the result is a subset of our
        // own array payload, so filter it in place instead of building a fresh
        // container through combine_containers. The mutable as_array() write
        // barrier keeps this alloc-free when we are the sole referent (rc == 1,
        // the common case for an accumulator after its first combine); a shared
        // array clones once — the same one allocation the generic path would
        // pay — then compacts. Result ⊆ the array ⇒ always still an array, so
        // no representation re-decision (deferred to optimize(), exactly as the
        // bitset_bitset defers). Mirrors that arm's slot handling;
        // only the kernel (and the filter polarity, keyed off op) differs.
        // (Materializing mode must not mutate *this — it takes the generic arm.)
        // mutate_left has already established sole ownership, so the payload
        // is written without a second write-barrier test; and a filter that
        // drops nothing leaves the same set, whose header is still exact.
        auto left_array{ detail::as_array_already_private( left_container ) };
        auto const unfiltered_count{ left_array.values.size() };
        detail::filter_array_bitset_inplace<layout_type>( left_array, right_container.as_bitset(), op == detail::set_operation::bit_and );
        if ( !left_array.values.empty() ) {
            if ( left_array.values.size() != unfiltered_count ) {
                left_array.sync_header();
            }
            result_->size_ += left_array.values.size();
            rewrite.keep( left );
        }
    }

    void array_run_filter_inplace( cursor const left, handle_type & left_container, handle_type const & right_container ) {
        // In-place array∩run / array\run: same contract as
        // array_bitset_filter_inplace (result ⊆ our own array payload — compact in
        // place, alloc-free at rc == 1, always still an array). Without
        // this arm every RUN-involved pair falls through to the generic
        // combine_containers visit machinery, whose per-pair dispatch +
        // scratch + representation re-decision dominates N-way-AND-fold
        // shapes over run-encoded (storage-optimize()d) operands.
        auto left_array{ detail::as_array_already_private( left_container ) };
        detail::filter_array_run_inplace<layout_type>( left_array, right_container.as_run(), op == detail::set_operation::bit_and );
        if ( !left_array.values.empty() ) {
            left_array.sync_header();
            result_->size_ += left_array.values.size();
            rewrite.keep( left );
        }
    }

    [[ gnu::noinline ]] void array_bitset_into( chunk_type const left_key, handle_type const & array_side, handle_type const & bitset_side ) {
        // Materializing array∩bitset (either orientation — the in-place
        // left-array case is array_bitset_filter_inplace's):
        // the result is an array ⊆ the array side, so write it inline into a
        // fresh handle, CRoaring-style, instead of paying the generic
        // visit/variant dispatch plus representation re-decision of
        // combine_containers (the dominant per-pair overhead in profiles).
        // Saturated bitset (its header keeps an exact count, see
        // bitset_ops.hpp's repair note): the intersection IS the array
        // side — share it via a CoW handle copy instead of probing every
        // key against all-ones words (the all-survive regime is the
        // filter kernel's slowest — store-to-load aliasing on the
        // coinciding cursors). Same shape as the full-domain-run test of array_run_into.
        if ( op == detail::set_operation::bit_and && detail::container_is_known_full<layout_type, CowPolicy>( bitset_side ) ) {
            if ( auto const count{ static_cast<size_type>( array_side.as_array().values.size() ) }; count != 0 ) {
                emit( left_key, handle_type{ array_side }, count );
            }
            return;
        }
        auto result{ open_array_result( [ & ] { return array_side.count(); } ) };
        auto result_array{ detail::as_array_already_private( *result.handle ) };
        detail::filter_array_bitset_into<layout_type>(
            array_side.as_array(),
            bitset_side.as_bitset(),
            op == detail::set_operation::bit_and,
            result_array.values
        );
        if ( !result_array.values.empty() ) {
            result_array.sync_header();
            auto const count{ static_cast<size_type>( result_array.values.size() ) };
            commit_result( left_key, result, count );
        }
    }

    // array-side ∩ run-side (the run on either side; an in-place left array is array_run_filter_inplace's): the result is
    // an array ⊆ the array side — written inline into a fresh/retired handle instead of paying the generic visit dispatch +
    // scratch + representation re-decision. This is the dominant fold pair when the ACCUMULATOR is run-encoded (a shallow
    // copy of a storage-optimize()d bitmap, a downstream N-way AND fold seed): run-left probe counts ran ~30x the
    // array-left ones on the run-heavy witness model. Both sides are only read (std::as_const), so a shared left
    // container needs no clone. Kept out of the walk's body: it is cold for array/bitset-dominated workloads, where
    // keeping it inline cost the bitset-heavy witness ~4% (spine i-cache footprint), the same mechanism as the AVX-512
    // in-place dispatch finding in bitset_ops.hpp.
    [[ gnu::noinline ]] void array_run_into( chunk_type const left_key, handle_type const & array_side, handle_type const & run_side ) {
        // Full-domain run (a storage-optimize()d saturated chunk — the common accumulator seed): the intersection IS the
        // array side, so share its payload via a CoW handle copy instead of galloping and memcpy-ing it into a fresh
        // container (CRoaring clones here; the CoW copy is strictly cheaper). Mirrors intersect_run_run's is_full fast path
        // and the saturated-bitset arm of array_bitset_into.
        if ( detail::container_is_known_full<layout_type, CowPolicy>( run_side ) ) {
            if ( auto const count{ static_cast<size_type>( array_side.as_array().values.size() ) }; count != 0 ) {
                emit( left_key, handle_type{ array_side }, count );
            }
            return;
        }
        auto result{ open_array_result( [ & ] { return array_side.count(); } ) };
        auto result_array{ detail::as_array_already_private( *result.handle ) };
        detail::filter_array_run_into<layout_type>( array_side.as_array(), run_side.as_run(), result_array.values );
        if ( !result_array.values.empty() ) {
            result_array.sync_header();
            auto const count{ static_cast<size_type>( result_array.values.size() ) };
            commit_result( left_key, result, count );
        }
    }

    // bitset ∩ run
    [[ gnu::noinline ]] void bitset_and_run( cursor const left, chunk_type const left_key, handle_type & left_container, handle_type const & right_container, bool const mutate_left ) {
        if ( uses_default_container_set && mutate_left ) {
            // In-place bitset∩run, where run_bitset_and would begin by copying the bitset into a block of
            // its own (the forms that do): the bits outside the runs are cleared in our own 8 KB block instead, and
            // the result stays a bitset, as bitset_bitset leaves it.
            // [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:run_bitset_container_intersection
            auto const form{ detail::run_bitset_form_of<layout_type>( right_container.as_run().runs.size(), detail::container_size( right_container ), array_to_bitset_threshold ) };
            if ( form == detail::run_bitset_form::dense_runs || form == detail::run_bitset_form::clone_and_recount ) {
                auto left_bitset{ detail::as_bitset_already_private( left_container ) };
                detail::intersect_bitset_runs_inplace<layout_type>( left_bitset, right_container.as_run(), form == detail::run_bitset_form::dense_runs );
                if ( auto const count{ left_bitset.size() }; count != 0 ) {
                    result_->size_ += count;
                    rewrite.keep( left );
                }
                return;
            }
        }
        run_bitset_and( left_key, left_container, right_container );
    }

    // Whatever no other arm takes: the pair is combined into a container of its own, by the visit over the kinds.
    [[ gnu::noinline ]] void generic( chunk_type const left_key, handle_type & left_container, handle_type const & right_container ) {
        auto container{ combine_containers_for_policy<Form>(
            left_container,
            right_container,
            op
        ) };
        auto const container_size{ detail::container_size( container ) };
        if ( container_size != 0 ) {
            emit( left_key, std::move( container ), container_size );
        }
    }

    bitmap *       result_;
    staged_storage staged_;
    handle_type *  empty_result_{ nullptr };   // the last result opened, when it came out empty and lies where it was opened
};

FRSR_ROARING_BITMAP_TEMPLATE
template <detail::set_operation Op, bool InPlace, detail::difference_form Form>
auto FRSR_ROARING_BITMAP::combine( bitmap const & other, bitmap * const out ) -> bitmap & {
    constexpr auto op      { Op };
    constexpr auto in_place{ InPlace };
    assert( in_place == ( out == nullptr ) );
    if constexpr ( table_sharing && InPlace ) {
        unshare();
    }
    constexpr auto keep_unmatched_left{ op == detail::set_operation::bit_andnot };
    // The count of a subtracting walk is kept, not recounted: it starts exact.
    assert( !( in_place && keep_unmatched_left ) || !counts_deferred() );
#if FRSR_ROARING_COMBINE_STATS
    detail::combine_stats().record_call( chunks_.size(), other.chunks_.size() );
#endif
    assert( ( in_place || !keep_unmatched_left ) && "materializing subtract has no caller/arm" );

    combine_walk<Op, InPlace, Form> walk{ *this, in_place ? *this : *out };
    auto left{ chunks_.begin() };
    auto right{ other.chunks_.begin() };
    // A walk that keeps the chunks the other side does not hold keeps their count too: it takes each chunk it
    // meets out of the count and puts back what remains, and reads nothing of the others. A walk that drops them
    // counts what it keeps.
    if ( in_place && !keep_unmatched_left ) { size_ = 0; }
    if ( !in_place ) {
        // One slot per possible match (chunk keys are unique on both sides): result
        // containers are built in their destination slots (chunk_store::open_back),
        // which must not relocate.
        out->chunks_.reserve( std::min( chunks_.size(), other.chunks_.size() ) );
    }

    try {
        while ( left != chunks_.end() ) {
            auto const left_key{ chunks_.key( left ) };
            while ( right != other.chunks_.end() && other.chunks_.key( right ) < left_key ) {
                ++right;
            }

            if ( right == other.chunks_.end() || left_key < other.chunks_.key( right ) ) {
                if ( !keep_unmatched_left ) {
                    if ( right == other.chunks_.end() ) {
                        break;  // bit_and: nothing to the right can match — drop the remainder via truncate
                    }
                    ++left;
                    continue;
                }
                if ( right == other.chunks_.end() ) {
                    // bit_andnot: nothing to the right can match — the remainder stays as it is.
                    walk.rewrite.keep_rest( left );
                    break;
                }
                // bit_andnot: the chunks below the other side's next key stay as they are, however many they are:
                // the walk gallops to that key instead of meeting them one by one.
                auto const next{ chunks_.lower_bound( other.chunks_.key( right ), left ) };
                walk.rewrite.keep_until( left, next );
                left = next;
                continue;
            }

            // The materializing form reads this bitmap only (a const one, reached through intersect_into), whose table may
            // be shared: it is read through the const table, and none of the arms that write it runs.
            auto       & left_container { InPlace ? chunks_.slot( left ) : const_cast<handle_type &>( std::as_const( chunks_ ).slot( left ) ) };
            walk.pair( left, left_key, left_container, other.chunks_.slot( right ) );
            ++left;
        }
    } catch ( ... ) {
        // In-place mode: a walk that an allocation failure stops keeps the result of the entries it has reached and
        // the entries it has not as they are (a materializing walk leaves a valid part of the result in `out`). A
        // handler rather than a guard, so that nothing outside the walk refers to its cursor.
        if constexpr ( !detail::allocation_failure_terminates ) {
            if ( in_place ) {
                // A subtracting walk has taken the chunk it stopped at out of the count, and no other.
                auto uncounted{ keep_unmatched_left };
                for ( ; left != chunks_.end(); ++left ) {
                    if ( auto const kept{ detail::container_size( chunks_.slot( left ) ) }; kept != 0 ) {
                        if ( !keep_unmatched_left || uncounted ) {
                            size_ += kept;
                        }
                        walk.rewrite.keep( left );
                    }
                    uncounted = false;
                }
                walk.rewrite.finish();
            }
        }
        throw;
    }

    if ( in_place ) {
        walk.rewrite.finish();
    }
    return *this;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::bulk_or_inplace( bitmap const & other, lazy_union_conversion const conversion, std::size_t const further_operands ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    // A fold that starts from a copy shares its table until a union adds something.
    if constexpr ( table_sharing ) {
        if ( shares_storage_with( other ) || unchanged_while_shared( [ this, &other ] { return !counts_deferred() && other.is_subset_of( *this ); } ) ) {
            return;
        }
    }
    // A union with itself adds nothing, and the arms below may write a chunk while they read the operand's.
    if ( this == &other ) [[unlikely]] {
        return;
    }
    // Counts are not maintained by the fold.
    size_ = size_deferred;
    auto const & rhs{ other.chunks_ };
    auto pos1{ chunks_.begin() };
    auto pos2{ rhs.begin() };
    // The bitset-with-bitset step counts, so it knows when it has completed the chunk, and the chunk then becomes the
    // full run. No other step counts: a chunk that an array or a run completes stays a bitset through the repair.
    // [croaring-ref] include/roaring/containers/containers.h:container_lazy_ior (bitset, bitset)
    auto const full_run_if_completed{ []( handle_type & accumulator ) {
        if ( accumulator.stored_cardinality() == layout_type::low_domain_size ) [[unlikely]] {
            accumulator = detail::full_run_handle<layout_type, CowPolicy>();
        }
    } };
    while ( pos1 != chunks_.end() && pos2 != rhs.end() ) {
        auto const left_key { chunks_.key( pos1 ) };
        auto const right_key{ rhs.key( pos2 ) };
        if ( left_key < right_key ) {
            ++pos1;  // this-only key: already in place, no move
            continue;
        }
        if ( right_key < left_key ) [[unlikely]] {  // other-only key: splice a copy in (rare on the leading edge)
            if ( detail::container_size( rhs.slot( pos2 ) ) != 0 ) {
                pos1 = chunks_.insert( pos1, right_key, rhs.slot( pos2 ) );
                ++pos1;
            }
            ++pos2;
            continue;
        }
        // same key: OR rhs[pos2] into chunks_[pos1] in place (lazy — no popcount).
        auto       & left_container { chunks_.slot( pos1 ) };
        auto const & right_container{ rhs.slot( pos2 ) };
        // [croaring-ref] roaring_bitmap_lazy_or_inplace skips the combine when
        // container_is_full(lhs) — OR into a saturated chunk is a no-op. A lazy
        // bitset may be full without us knowing (cardinality stale), so this only
        // fires when the header still carries an exact full count (fresh copy of a
        // full operand, or a prior card-updating bulk OR below).
        if ( detail::container_is_known_full<layout_type, CowPolicy>( left_container ) ) {
            ++pos1;
            ++pos2;
            continue;
        }
        // An array operand comes before the other kinds: a fold of many sparse bitmaps takes this step for nearly every
        // chunk, with a handful of values each time. It then runs through few branches and few lines of code, which
        // matters when the other hardware thread of the core is busy and instructions arrive slowly.
        if ( right_container.holds_array() ) {
            // [croaring-ref] include/roaring/containers/containers.h:container_lazy_ior (bitset, array)
            if ( left_container.holds_bitset() ) {
                auto left_bitset{ left_container.as_bitset() };
                detail::or_array_into_bitset_inplace<true, layout_type>( left_bitset, right_container.as_array() );
                ++pos1;
                ++pos2;
                continue;
            }
            // A small array pair merges in place (lazy_union_array_bound, tuning.hpp:
            // the reference converts unconditionally; the bound is where that
            // measurably loses), while the merge stays below the threshold: the
            // repair leaves arrays as they are.
            if ( left_container.holds_array() &&
                 ( static_cast<std::size_t>( left_container.count() ) + right_container.count() ) <= std::min<std::size_t>( detail::lazy_union_array_bound, array_to_bitset_threshold - 1U ) ) {
                auto const held{ static_cast<std::size_t>( left_container.count() ) };
                detail::union_array_array_inplace<layout_type>( left_container.as_array(), right_container.as_array() );
                // A union that keeps growing ends as a bitset, which is what the reference makes of it at the first fold, so
                // it is not merged into once more for every operand that is left: when the values this operand added, once
                // more for each of them, would take the array past the bound, the accumulator is converted now. One whose
                // operands add nothing (the same few values in all of them) stays the array it is.
                if ( further_operands != 0 ) {
                    auto const merged{ static_cast<std::size_t>( left_container.count() ) };
                    auto const added { merged - held };
                    if ( added != 0 && further_operands > ( detail::lazy_union_array_bound - std::min( merged, detail::lazy_union_array_bound ) ) / added ) {
                        auto const values{ std::as_const( left_container ).as_array().values };
                        left_container = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
                    }
                }
                ++pos1;
                ++pos2;
                continue;
            }
        }
        // A full run operand is the result as it is, whatever the accumulator chunk is, when the caller asked for the
        // conversion.
        // [croaring-ref] include/roaring/containers/containers.h:container_lazy_ior (bitset, run: a full run operand)
        if ( conversion == lazy_union_conversion::bitset && right_container.holds_run() && detail::container_is_known_full<layout_type, CowPolicy>( right_container ) ) {
            left_container = right_container;
            ++pos1;
            ++pos2;
            continue;
        }
        // Bitset accumulator, run operand: the run ranges are set in the accumulator's own
        // block, and its count and endpoints stay stale until the repair. The mutable
        // as_bitset() write barrier clones a shared block first, as for an array operand.
        // [croaring-ref] include/roaring/containers/containers.h:container_lazy_ior (bitset, run)
        if ( left_container.holds_bitset() && right_container.holds_run() ) {
            auto left_bitset{ left_container.as_bitset() };
            auto & words{ left_bitset.words.as_array() };
            detail::set_runs_in_words<layout_type>( words, right_container.as_run().runs );
            left_bitset.mark_cardinality_stale();
            left_bitset.mark_endpoints_stale();
            ++pos1;
            ++pos2;
            continue;
        }
        // The caller asked for the accumulator to become a bitset: a run chunk at its first fold, an array chunk when
        // the operand is a run chunk. The same two chunks are then looked at again, and the arms for a bitset accumulator
        // OR the operand into it.
        // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_lazy_or_inplace (container_to_bitset)
        if ( conversion == lazy_union_conversion::bitset ) {
            // The slot is replaced as a whole: the old payload is read through a const view, which avoids the clone
            // a mutable view would make of a shared one.
            if ( left_container.holds_run() ) {
                left_container = detail::bitset_handle_from_runs<layout_type, CowPolicy>( std::as_const( left_container ).as_run().runs );
                continue;
            }
            if ( left_container.holds_array() && right_container.holds_run() ) {
                auto const values{ std::as_const( left_container ).as_array().values };
                left_container = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
                continue;
            }
        }
        if ( left_container.holds_bitset() && right_container.holds_bitset() ) {
            // Prefer the card-updating bulk OR (outlined) so chunks that
            // saturate mid-fold become known-full for later skips. nocard
            // lazy OR left for non-bulk callers.
            detail::or_bitset_bitset_inplace_bulk<layout_type>( left_container.as_bitset(), right_container.as_bitset() );
            full_run_if_completed( left_container );
            ++pos1;
            ++pos2;
            continue;
        }
        // An array accumulator that is not merged into above becomes a bitset, whatever its size, and the same two chunks
        // are then looked at again: the arms above OR this operand, and every later one, into that block in place. That is
        // the reference's in-place lazy union with bitsetconversion (LAZY_OR_BITSET_CONVERSION is true): an array-merge arm
        // that kept small accumulators as arrays rewrote the whole accumulator on every fold — O(K·n) per chunk — and
        // measured 2.4x the reference on a 16-way union of 32-element operands.
        if ( left_container.holds_array() && !right_container.holds_run() ) {
            // std::as_const avoids an unneeded write-barrier clone under a
            // refcounted CowPolicy: left_container is about to be wholly
            // replaced below, so any clone the mutable as_array() would
            // trigger is discarded immediately.
            auto const values{ std::as_const( left_container ).as_array().values };
            left_container = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
            continue;
        }
        // Run-typed operand (no SIMD in-place form): materialized combine into the slot, which reads the
        // exact count of a bitset it meets.
        left_container.settle_cardinality();
        left_container = combine_containers_for_policy( left_container, right_container, detail::set_operation::bit_or );
        ++pos1;
        ++pos2;
    }
    // Tail: append other's remaining chunks (copies).
    while ( pos2 != rhs.end() ) {
        if ( detail::container_size( rhs.slot( pos2 ) ) != 0 ) {
            chunks_.push_back( rhs.key( pos2 ), rhs.slot( pos2 ) );
        }
        ++pos2;
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::bulk_or_finish() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    // A fold none of whose steps changed a shared table leaves it as it was: there is nothing to finish.
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this ] { return !counts_deferred(); } ) ) {
            return;
        }
    }
    repair_cardinality();
    for ( auto & slot : chunks_.slots() ) {
        slot = optimize_container_for_policy( std::move( slot ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::bulk_or_finish_keep_bitsets() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    // A fold none of whose steps changed a shared table leaves it as it was: there is nothing to finish.
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this ] { return !counts_deferred(); } ) ) {
            return;
        }
    }
    repair_cardinality();  // bulk_or_intermediate left bitset cardinalities stale
    for ( auto & slot : chunks_.slots() ) {
        slot = optimize_container_keep_bitsets_for_policy<run_selection_eager>( std::move( slot ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::bulk_or_repair_after_lazy() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    // A fold none of whose steps changed a shared table leaves it as it was: there is nothing to finish.
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this ] { return !counts_deferred(); } ) ) {
            return;
        }
    }
    // The reference's repair of every chunk in one walk: a bitset gets its count, and is an array below the array limit,
    // a bitset at any count above it (a full one too); a run is re-decided.
    // [croaring-ref] include/roaring/containers/containers.h:container_repair_after_lazy
    if constexpr ( table_sharing ) {
        unshare();
    }
    // the count is stored once it is complete: a failure below leaves the size as it was
    size_type total{ 0 };
    for ( auto & slot : chunks_.slots() ) {
        if ( slot.holds_bitset() ) {
            settle_bitset_cardinality( slot );
            if ( slot.cardinality() < array_to_bitset_threshold ) {
                auto array{ detail::array_from_bitset<layout_type, CowPolicy>(
                    std::as_const( slot ).as_bitset(),
                    slot.cardinality()
                ) };
                slot = std::move( array );   // the bitset's block goes back to the allocator here, as in the reference
            }
        } else if ( slot.holds_run() ) {
            slot = optimize_container_for_policy<run_selection_eager>( std::move( slot ) );
        }
        total += detail::container_size( slot );
    }
    size_ = total;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::or_many_in_place( std::span<bitmap const * const> const others ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    auto left{ others.size() };
    try {
        for ( auto const other : others ) {
            --left;
            if ( other != nullptr ) {
                bulk_or_inplace( *other, lazy_union_conversion::none, left );
            }
        }
        bulk_or_repair_after_lazy();
    } catch ( ... ) {
        settle_counts();   // what has been united stays, counted
        throw;
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::or_many_sorted_in_place( std::span<bitmap const *> others ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    auto const held{ std::ranges::partition( others, []( bitmap const * const other ) { return other != nullptr; } ).begin() };
    std::ranges::sort( others.begin(), held, []( bitmap const * const lhs, bitmap const * const rhs ) {
        return lhs->data_byte_size() > rhs->data_byte_size();
    } );
    or_many_in_place( { others.begin(), held } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::or_many_heap_in_place( std::span<bitmap const *> others ) noexcept( detail::allocation_failure_terminates ) {
    or_many_sorted_in_place( others );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::xor_result_for_policy( handle_type container ) -> handle_type {
    if constexpr ( uses_default_container_set ) {
        return container;
    } else {
        return optimize_container_for_policy( std::move( container ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::xor_containers_for_policy( handle_type const & lhs, handle_type const & rhs ) -> handle_type {
    return xor_result_for_policy( detail::xor_containers<layout_type, CowPolicy>( lhs, rhs, array_to_bitset_threshold ) );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::settle_xor_bitset( handle_type && container, detail::chunk_store<layout_type, CowPolicy> & store ) -> handle_type {
    return detail::settle_xor_bitset<layout_type, CowPolicy>(
        std::move( container ), array_to_bitset_threshold, [ &store ]( handle_type && vacated ) noexcept {
            store.try_retire( std::move( vacated ) );
        } );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::xor_pair( detail::chunk_store<layout_type, CowPolicy> & store, handle_type const & lhs, handle_type const & rhs ) -> handle_type {
    if ( lhs.holds_array() && rhs.holds_array() ) {
        return xor_result_for_policy( detail::xor_array_array<layout_type, CowPolicy>( lhs.as_array(), rhs.as_array(), array_to_bitset_threshold ) );
    }
    if ( lhs.holds_bitset() && rhs.holds_bitset() ) {
        return settle_xor_bitset( combine_bitset_bitset_for_policy(
            lhs.as_bitset(), rhs.as_bitset(), detail::set_operation::bit_xor, store.take_retired( detail::container_kind::bitset ) ), store );
    }
    return xor_containers_for_policy( lhs, rhs );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::xor_same_key( detail::chunk_store<layout_type, CowPolicy> & store, handle_type & left_container, handle_type const & right_container ) {
    if ( left_container.holds_bitset() && left_container.payload_is_unshared() ) {
        if ( right_container.holds_bitset() ) {
            detail::combine_bitset_bitset_inplace<layout_type>( left_container.as_bitset(), right_container.as_bitset(), detail::set_operation::bit_xor );
        } else if ( right_container.holds_array() ) {
            detail::xor_array_into_bitset_inplace<false, layout_type>( left_container.as_bitset(), right_container.as_array() );
        } else {
            detail::xor_runs_into_bitset_inplace<false, layout_type>( left_container.as_bitset(), right_container.as_run() );
        }
        left_container = settle_xor_bitset( std::move( left_container ), store );
        return;
    }
    left_container = xor_pair( store, left_container, right_container );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::xor_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( &scratch != this && &scratch != &other );
    scratch.clear_keep_capacity();
    if ( this == &other ) {
        return;
    }
    scratch.chunks_.reserve( chunks_.size() + other.chunks_.size() );
    auto const push_alone{ [ & ]( chunk_type const key, handle_type const & container ) {
        if ( auto const count{ detail::container_size( container ) }; count != 0 ) {
            scratch.chunks_.push_back( key, container );
            scratch.size_ += count;
        }
    } };
    auto left{ chunks_.begin() };
    auto right{ other.chunks_.begin() };
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            push_alone( left_key, chunks_.slot( left ) );
            ++left;
        } else if ( right_key < left_key ) {
            push_alone( right_key, other.chunks_.slot( right ) );
            ++right;
        } else {
            auto container{ xor_pair( scratch.chunks_, chunks_.slot( left ), other.chunks_.slot( right ) ) };
            if ( auto const count{ detail::container_size( container ) }; count != 0 ) {
                scratch.chunks_.push_back( left_key, std::move( container ) );
                scratch.size_ += count;
            }
            ++left;
            ++right;
        }
    }
    for ( ; left != chunks_.end(); ++left ) {
        push_alone( chunks_.key( left ), chunks_.slot( left ) );
    }
    for ( ; right != other.chunks_.end(); ++right ) {
        push_alone( other.chunks_.key( right ), other.chunks_.slot( right ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::xor_merge( bitmap const & other ) -> bitmap & {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if ( shares_storage_with( other ) ) {
            clear();
            return *this;
        }
    }
    if ( this == &other ) {
        clear();
        return *this;
    }
    if ( other.chunks_.empty() ) {
        return *this;
    }
    if ( chunks_.empty() ) {
        return *this = other;
    }
    if constexpr ( table_sharing ) {
        unshare();
    }
    auto left{ chunks_.begin() };
    auto right{ other.chunks_.begin() };
    bool cancelled{ false };
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            ++left;
        } else if ( right_key < left_key ) {
            break;
        } else {
            auto       & left_container { chunks_.slot( left ) };
            auto const & right_container{ other.chunks_.slot( right ) };
            {
                size_reconciliation const reconcile{ size_, left_container };
                xor_same_key( chunks_, left_container, right_container );
            }
            ++right;
            if ( detail::container_size( left_container ) == 0 ) {
                cancelled = true;
                break;   // `left` stays on the emptied slot, which the rebuild below drops
            }
            ++left;
        }
    }
    if ( right == other.chunks_.end() && !cancelled ) {
        return *this;
    }

    try {
    detail::chunk_store<layout_type, CowPolicy> merged;
    merged.reserve( chunks_.size() + other.chunks_.size() );
    for ( auto kept{ chunks_.begin() }; kept != left; ++kept ) {
        merged.push_back( chunks_.key( kept ), std::move( chunks_.slot( kept ) ) );
    }
    auto const keep_left{ [ & ]( auto const at ) {
        if ( detail::container_size( chunks_.slot( at ) ) != 0 ) {
            merged.push_back( chunks_.key( at ), std::move( chunks_.slot( at ) ) );
        }
    } };
    auto const take_right{ [ & ]( auto const at ) {
        auto const & container{ other.chunks_.slot( at ) };
        if ( auto const count{ detail::container_size( container ) }; count != 0 ) {
            size_ += count;
            merged.push_back( other.chunks_.key( at ), container );
        }
    } };
    while ( left != chunks_.end() && right != other.chunks_.end() ) {
        auto const left_key { chunks_.key( left ) };
        auto const right_key{ other.chunks_.key( right ) };
        if ( left_key < right_key ) {
            keep_left( left );
            ++left;
        } else if ( right_key < left_key ) {
            take_right( right );
            ++right;
        } else {
            auto       & left_container { chunks_.slot( left ) };
            auto const & right_container{ other.chunks_.slot( right ) };
            {
                size_reconciliation const reconcile{ size_, left_container };
                xor_same_key( merged, left_container, right_container );
            }
            keep_left( left );
            ++left;
            ++right;
        }
    }
    for ( ; left != chunks_.end(); ++left ) { keep_left( left ); }
    for ( ; right != other.chunks_.end(); ++right ) { take_right( right ); }
    chunks_ = std::move( merged );
    } catch ( ... ) {
        clear();   // slots have been moved into `merged`: what is left of the table is not the bitmap
        throw;
    }
    return *this;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::bulk_xor_intermediate( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    if constexpr ( table_sharing ) {
        if ( this == &other || shares_storage_with( other ) ) {
            clear();
            return;
        }
        if ( unchanged_while_shared( [ &other ] { return other.chunks_.empty(); } ) ) {
            return;
        }
    }
    // Counts are not maintained by the fold.
    size_ = size_deferred;
    if ( this == &other ) {
        clear();
        return;
    }
    auto const & rhs{ other.chunks_ };
    auto pos1{ chunks_.begin() };
    auto pos2{ rhs.begin() };
    while ( pos1 != chunks_.end() && pos2 != rhs.end() ) {
        auto const left_key { chunks_.key( pos1 ) };
        auto const right_key{ rhs.key( pos2 ) };
        if ( left_key < right_key ) {
            ++pos1;
            continue;
        }
        if ( right_key < left_key ) {
            if ( detail::container_size( rhs.slot( pos2 ) ) != 0 ) {
                pos1 = chunks_.insert( pos1, right_key, rhs.slot( pos2 ) );
                ++pos1;
            }
            ++pos2;
            continue;
        }
        lazy_xor_same_key( chunks_, chunks_.slot( pos1 ), rhs.slot( pos2 ) );
        ++pos1;
        ++pos2;
    }
    for ( ; pos2 != rhs.end(); ++pos2 ) {
        if ( detail::container_size( rhs.slot( pos2 ) ) != 0 ) {
            chunks_.push_back( rhs.key( pos2 ), rhs.slot( pos2 ) );
        }
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::lazy_xor_same_key( detail::chunk_store<layout_type, CowPolicy> & store, handle_type & left_container, handle_type const & right_container ) {
    if ( left_container.holds_array() && right_container.holds_array() &&
         left_container.count() + right_container.count() > detail::lazy_xor_array_bound ) {
        left_container = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>(
            { std::as_const( left_container ).as_array().values.data(), left_container.count() } );
    } else if ( left_container.holds_array() && right_container.holds_bitset() ) {
        auto result{ detail::clone_bitset_words<layout_type, CowPolicy>( right_container.as_bitset() ) };
        detail::xor_array_into_bitset_inplace<true, layout_type>( result.as_bitset(), std::as_const( left_container ).as_array() );
        left_container = std::move( result );
        return;
    }
    if ( left_container.holds_bitset() ) {
        if ( right_container.holds_bitset() ) {
            detail::xor_bitset_bitset_inplace_lazy<layout_type>( left_container.as_bitset(), right_container.as_bitset() );
            return;
        }
        if ( right_container.holds_array() ) {
            detail::xor_array_into_bitset_inplace<true, layout_type>( left_container.as_bitset(), right_container.as_array() );
            return;
        }
        detail::xor_runs_into_bitset_inplace<true, layout_type>( left_container.as_bitset(), right_container.as_run() );
        return;
    }
    left_container = xor_pair( store, left_container, right_container );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::bulk_xor_repair_after_lazy() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    // A fold none of whose steps changed a shared table leaves it as it was: there is nothing to finish.
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this ] { return !counts_deferred(); } ) ) {
            return;
        }
    }
    repair_cardinality();
    bool any_empty{ false };
    for ( auto & slot : chunks_.slots() ) {
        if ( slot.holds_bitset() && slot.cardinality() < array_to_bitset_threshold ) {
            slot = settle_xor_bitset( std::move( slot ), chunks_ );
        } else if ( slot.holds_run() ) {
            slot = optimize_container_for_policy<run_selection_eager>( std::move( slot ) );
        }
        any_empty |= slot.cardinality() == 0;
    }
    if ( any_empty ) {
        detail::interop_engine<bitmap>::drop_empty_chunks( *this );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::xor_many_in_place( std::span<bitmap const * const> const others ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    try {
        for ( auto const other : others ) {
            if ( other != nullptr ) {
                bulk_xor_intermediate( *other );
            }
        }
        bulk_xor_repair_after_lazy();
    } catch ( ... ) {
        clear();   // the folded containers are not counted and some may have cancelled: valid, contents unspecified
        throw;
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::xor_many( std::span<bitmap const * const> const operands ) noexcept( detail::allocation_failure_terminates ) -> bitmap {
    bitmap result;
    result.xor_many_in_place( operands );
    return result;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::and_many_sorted_in_place( std::span<bitmap const *> others ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    auto const held{ std::ranges::partition( others, []( bitmap const * const other ) { return other != nullptr; } ).begin() };
    std::ranges::sort( others.begin(), held, []( bitmap const * const lhs, bitmap const * const rhs ) {
        return lhs->data_byte_size() < rhs->data_byte_size();
    } );
    for ( auto const other : std::span{ others.begin(), held } ) {
        *this &= *other;
        if ( empty() ) {
            return;
        }
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many_cardinality( std::span<bitmap const * const> const operands ) -> size_type {
    and_many_scratch scratch;
    size_type total{ 0 };
    and_many_walk( operands, [ & ]( chunk_type const, std::span<handle_type const * const> const ordered ) {
        // The largest container is only counted against the intersection of the others, never
        // combined with it.
        if ( ordered.size() == 1 ) {
            total += ordered[ 0 ]->cardinality();
        } else if ( ordered.size() == 2 ) {
            total += and_many_count_pair( *ordered[ 0 ], *ordered[ 1 ], scratch );
        } else {
            bool owned{ false };
            if ( auto const * const acc{ and_chunk( ordered.first( ordered.size() - 1 ), scratch, owned ) } ) {
                total += and_many_count_pair( *acc, *ordered.back(), scratch );
            }
        }
        return true;
    } );
    return total;
}

FRSR_ROARING_BITMAP_TEMPLATE
bool FRSR_ROARING_BITMAP::and_many_intersects( std::span<bitmap const * const> const operands ) {
    and_many_scratch scratch;
    bool found{ false };
    and_many_walk( operands, [ & ]( chunk_type const, std::span<handle_type const * const> const ordered ) {
        if ( ordered.size() == 1 ) {
            found = true;
        } else if ( ordered.size() == 2 ) {
            found = detail::container_intersects( *ordered[ 0 ], *ordered[ 1 ] );
        } else {
            bool owned{ false };
            auto const * const acc{ and_chunk( ordered.first( ordered.size() - 1 ), scratch, owned ) };
            found = acc != nullptr && detail::container_intersects( *acc, *ordered.back() );
        }
        return !found;
    } );
    return found;
}

FRSR_ROARING_BITMAP_TEMPLATE
bool FRSR_ROARING_BITMAP::and_many_intersects( std::span<bitmap const * const> const operands, bitmap const & other ) {
    FRSR_ROARING_INDETERMINATE and_many_buffer<bitmap const *> all{ operands.size() + 1 };
    std::size_t count{ 0 };
    for ( auto const * const operand : operands ) {
        if ( operand != nullptr ) { all.data[ count++ ] = operand; }
    }
    all.data[ count++ ] = &other;
    return and_many_intersects( std::span<bitmap const * const>{ all.data, count } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::intersect_into( typed_view<bitmap> const view, bitmap & out ) const noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( &out != this && &out != &view.get() );
    if ( &view.get() == this ) {
        // the view names this bitmap: the answer is this bitmap, copied (a counted copy would write the counts of a view's bitmap)
        std::array<bitmap const *, 1> const same{ this };
        and_many_into( same, out );
        return;
    }
    detail::store_source source{ view.get().chunks_ };
    detail::interop_engine<bitmap>::and_stream_into( *this, source, out );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::difference_into( typed_view<bitmap> const view, bitmap & out ) const noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( &out != this && &out != &view.get() );
    detail::store_source source{ view.get().chunks_ };
    detail::interop_engine<bitmap>::andnot_stream_into( *this, source, out );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many( std::span<bitmap const * const> const operands ) -> bitmap {
    bitmap result;
    and_many_into( operands, result );
    return result;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::and_many_into( std::span<bitmap const * const> const operands, bitmap & result ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    assert( std::ranges::none_of( operands, [ &result ]( bitmap const * const operand ) { return operand == &result; } ) && "the result is none of the operands" );
    result.clear_keep_capacity();
    and_many_scratch scratch;
    and_many_walk( operands, [ & ]( chunk_type const key, std::span<handle_type const * const> const ordered ) {
        bool owned{ false };
        auto const * const acc{ and_chunk( ordered, scratch, owned ) };
        if ( acc == nullptr ) {
            return true;
        }
        auto const count{ static_cast<size_type>( acc->cardinality() ) };
        if ( !owned ) {
            // the only operand: a copy of its container that shares nothing with it (a counted copy would write the
            // operand's reference count)
            result.chunks_.push_back( key, detail::interop_engine<bitmap>::own( *acc ) );
        } else if ( auto & mine{ const_cast<handle_type &>( *acc ) }; mine.holds_bitset() && count < array_to_bitset_threshold ) {
            result.chunks_.push_back( key, detail::array_handle_from_container<layout_type, CowPolicy>( mine ) );
        } else {
            // the accumulator moves into the result; it carries on with a payload the result's table retired when it was
            // cleared (the previous result of a reused bitmap), if there is one, instead of allocating the next one
            auto const kind{ mine.kind() };
            result.chunks_.push_back( key, std::move( mine ) );
            result.chunks_.take_retired_into( &mine, kind );
        }
        result.size_ += count;
        return true;
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::borrowed_copy( typed_view<bitmap> const view ) noexcept( detail::allocation_failure_terminates ) -> bitmap {
    FRSR_ROARING_WRITE_SCOPE;
    bitmap result;
    auto const & source{ view.get().chunks_ };
    result.chunks_.reserve( source.size() );
    for ( auto at{ source.begin() }; at != source.end(); ++at ) {
        // built in the table's own storage, as a combine builds its result
        ::new ( static_cast<void *>( result.chunks_.open_back() ) ) handle_type( handle_type::make_borrowed_alias( source.slot( at ) ) );
        result.chunks_.commit_back( source.key( at ) );
    }
    result.size_ = view.get().size_;
    return result;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::and_many_seed_bitset( and_many_scratch & scratch, handle_type const & source ) {
    auto & acc{ scratch.bitset_acc };
    detail::ensure_bitset_block( acc );
    auto words{ acc.as_bitset() };
    std::memcpy( words.words.as_array().data(), source.as_bitset().words.as_array().data(), layout_type::word_count * sizeof( std::uint64_t ) );
    words.cardinality = static_cast<std::uint32_t>( source.cardinality() );
    words.mark_endpoints_stale();
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many_count_pair( handle_type const & acc, handle_type const & last, and_many_scratch & scratch ) -> size_type {
    if ( !( acc.holds_array() && last.holds_array() ) ) {
        return static_cast<size_type>( detail::container_intersect_cardinality<layout_type, CowPolicy>( acc, last ) );
    }
    auto common{ scratch.array_alt.as_array() };
    detail::combine_array_array_into<layout_type>( acc.as_array(), last.as_array(), detail::set_operation::bit_and, common.values );
    return static_cast<size_type>( common.values.size() );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_chunk( std::span<handle_type const * const> const ordered, and_many_scratch & scratch, bool & owned ) -> handle_type const * {
    owned = false;
    if ( ordered.size() == 1 ) {
        return ordered[ 0 ];
    }
    owned = true;
    auto const & seed{ *ordered[ 0 ] };
    handle_type * acc{};
    switch ( seed.kind() ) {
        case detail::container_kind::array: {
            auto const source{ seed.as_array() };
            auto       target{ scratch.array_acc.as_array() };
            detail::resize_uninitialized( target.values, source.values.size() );
            std::memcpy( target.values.data(), source.values.data(), source.values.size() * sizeof( low_type ) );
            target.sync_header();
            acc = &scratch.array_acc;
            break;
        }
        case detail::container_kind::bitset:
            and_many_seed_bitset( scratch, seed );
            acc = &scratch.bitset_acc;
            break;
        case detail::container_kind::run:
            // read in place: the first step writes to a scratch handle
            break;
    }

    auto const * run_seed{ seed.holds_run() ? &seed : nullptr };
    for ( std::size_t i{ 1 }; i < ordered.size(); ++i ) {
        auto const & other{ *ordered[ i ] };
        if ( run_seed != nullptr || acc->holds_run() ) {
            acc      = and_many_run_step( run_seed != nullptr ? *run_seed : std::as_const( *acc ), other, scratch );
            run_seed = nullptr;
        } else if ( acc->holds_array() ) {
            auto array{ acc->as_array() };
            switch ( other.kind() ) {
                case detail::container_kind::array : detail::intersect_array_array_inplace<layout_type>( array, other.as_array() ); break;
                case detail::container_kind::bitset: detail::filter_array_bitset_inplace  <layout_type>( array, other.as_bitset(), true ); break;
                case detail::container_kind::run   : detail::filter_array_run_inplace     <layout_type>( array, other.as_run(), true ); break;
            }
            array.sync_header();
        } else {
            switch ( other.kind() ) {
                case detail::container_kind::bitset:
                    detail::combine_bitset_bitset_inplace<layout_type, CowPolicy>( acc->as_bitset(), other.as_bitset(), detail::set_operation::bit_and );
                    break;
                case detail::container_kind::array: {
                    auto alt{ scratch.array_alt.as_array() };
                    detail::filter_array_bitset_into<layout_type>( other.as_array(), std::as_const( *acc ).as_bitset(), true, alt.values );
                    alt.sync_header();
                    std::swap( scratch.array_acc, scratch.array_alt );
                    acc = &scratch.array_acc;
                    break;
                }
                case detail::container_kind::run:
                    detail::ensure_bitset_block( scratch.bitset_alt );
                    detail::intersect_run_bitset_into<layout_type, CowPolicy>( other.as_run(), std::as_const( *acc ).as_bitset(), scratch.bitset_alt );
                    std::swap( scratch.bitset_acc, scratch.bitset_alt );
                    acc = &scratch.bitset_acc;
                    break;
            }
        }
        if ( acc->cardinality() == 0 ) {
            return nullptr;
        }
    }
    return acc->holds_run() ? and_many_settle_run( acc, scratch ) : acc;
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many_run_step( handle_type const & run, handle_type const & other, and_many_scratch & scratch ) -> handle_type * {
    switch ( other.kind() ) {
        case detail::container_kind::run: {
            auto & alt{ scratch.run_alt };
            if ( !alt.holds_run() ) {
                alt = handle_type::make_run();
            }
            auto target{ alt.as_run() };
            auto const cardinality{ detail::intersect_run_run_into<layout_type>( run.as_run(), other.as_run(), target.runs ) };
            alt.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
            if ( cardinality != 0 ) {
                alt.set_endpoints( target.runs.front().begin, target.runs.back().end );
            }
            std::swap( scratch.run_acc, alt );
            return &scratch.run_acc;
        }
        case detail::container_kind::array: {
            auto target{ scratch.array_acc.as_array() };
            detail::filter_array_run_into<layout_type>( other.as_array(), run.as_run(), target.values );
            target.sync_header();
            return &scratch.array_acc;
        }
        case detail::container_kind::bitset:
            detail::ensure_bitset_block( scratch.bitset_alt );
            detail::intersect_run_bitset_into<layout_type, CowPolicy>( run.as_run(), other.as_bitset(), scratch.bitset_alt );
            std::swap( scratch.bitset_acc, scratch.bitset_alt );
            return &scratch.bitset_acc;
    }
    std::unreachable();
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many_settle_run( handle_type * const acc, and_many_scratch & scratch ) -> handle_type * {
    auto const cardinality{ static_cast<std::size_t>( acc->cardinality() ) };
    auto const run_bytes  { acc->as_run().runs.size() * sizeof( typename detail::run_container<layout_type>::run ) };
    auto const array_bytes{ cardinality * sizeof( low_type ) };
    constexpr auto bitset_bytes{ layout_type::word_count * sizeof( std::uint64_t ) };
    if ( run_bytes <= array_bytes && !( cardinality >= array_to_bitset_threshold && bitset_bytes <= run_bytes ) ) {
        return acc;
    }
    return and_many_expand_run( *acc, scratch );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many_expand_run( handle_type const & run, and_many_scratch & scratch ) -> handle_type * {
    auto const runs{ run.as_run() };
    if ( run.cardinality() < array_to_bitset_threshold ) {
        auto target{ scratch.array_acc.as_array() };
        detail::resize_uninitialized( target.values, run.cardinality() );
        auto * out{ target.values.data() };
        for ( auto const & each : runs.runs ) {
            for ( auto value{ static_cast<std::uint32_t>( each.begin ) }; value <= each.end; ++value ) {
                *out++ = static_cast<low_type>( value );
            }
        }
        target.sync_header();
        return &scratch.array_acc;
    }
    auto & bits{ scratch.bitset_acc };
    detail::ensure_bitset_block( bits );
    auto words{ bits.as_bitset() };
    std::memset( words.words.as_array().data(), 0, layout_type::word_count * sizeof( std::uint64_t ) );
    detail::set_runs_in_words<layout_type>( words.words.as_array(), runs.runs );
    words.cardinality = static_cast<std::uint32_t>( run.cardinality() );
    words.mark_endpoints_stale();
    return &scratch.bitset_acc;
}

FRSR_ROARING_BITMAP_TEMPLATE
std::size_t FRSR_ROARING_BITMAP::shrink_to_fit() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    // A shared table frees nothing while a co-owner holds it: the call is skipped.
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this ] { return chunks_.shared(); } ) ) {
            return 0;
        }
    }
    std::size_t freed{ 0 };
    for ( auto & slot : chunks_.slots() ) {
        freed += detail::container_shrink_to_fit( slot );
    }
    chunks_.shrink_to_fit();
    return freed;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::promote_large_arrays( std::uint16_t const threshold ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this, threshold ] {
            return std::ranges::none_of( std::as_const( chunks_ ).slots(), [ threshold ]( handle_type const & slot ) { return slot.holds_array() && slot.count() >= threshold; } );
        } ) ) {
            return;
        }
    }
    for ( auto & slot : chunks_.slots() ) {
        if ( slot.holds_array() && slot.count() >= threshold ) {
            if constexpr ( supports_bitset_container ) {
                // std::as_const avoids an unneeded write-barrier clone under a
                // refcounted CowPolicy: slot is about to be wholly replaced below.
                auto const values{ std::as_const( slot ).as_array().values };
                slot = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
            } else {
                slot = optimize_container_for_policy( std::move( slot ) );
            }
        }
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::optimize() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if constexpr ( detail::table_sharing_policy::optimize_aside ) {
            if ( ran_aside_while_shared( []( bitmap & aside ) { aside.optimize(); } ) ) {
                return;
            }
        } else {
            unshare();
        }
    }
    for ( auto & slot : chunks_.slots() ) {
        if constexpr ( uses_default_container_set ) {
            if ( detail::run_is_settled( slot, array_to_bitset_threshold ) ) {
                continue;
            }
        }
        slot = optimize_container_for_policy<run_selection_eager>( std::move( slot ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::optimize_keep_bitsets() noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if constexpr ( detail::table_sharing_policy::optimize_aside ) {
            if ( ran_aside_while_shared( []( bitmap & aside ) { aside.optimize_keep_bitsets(); } ) ) {
                return;
            }
        } else {
            unshare();
        }
    }
    for ( auto & slot : chunks_.slots() ) {
        if constexpr ( supports_bitset_container && uses_default_container_set ) {
            if ( slot.holds_bitset() ) {
                // Run encoding is reconsidered from the words, and a bitset that stays is the very handle: the
                // slot is moved in, so a shared payload is never cloned on a call that usually changes nothing.
                slot = detail::optimize_bitset_run_only<layout_type, CowPolicy>( std::move( slot ) );
                continue;
            }
        } else if constexpr ( supports_bitset_container ) {
            if ( slot.holds_bitset() ) {
                auto optimized{ optimize_container_for_policy<run_selection_eager>( handle_type{ slot } ) };
                if ( !optimized.holds_array() ) {
                    slot = std::move( optimized );
                }
                continue;
            }
        }
        if constexpr ( uses_default_container_set ) {
            if ( detail::run_is_settled( slot, array_to_bitset_threshold ) ) {
                continue;
            }
        }
        slot = optimize_container_keep_bitsets_for_policy<run_selection_eager>( std::move( slot ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
std::size_t FRSR_ROARING_BITMAP::run_shaped_run_count( handle_type const & chunk, std::size_t const min_mean_run_length ) noexcept {
    assert( min_mean_run_length != 0 );
    if ( chunk.holds_run() ) {
        return 0;
    }
    auto const cardinality{ detail::container_size( chunk ) };
    if ( cardinality < min_mean_run_length ) {
        // Fewer values than the bar (none at all included): no run count meets it, and the payload is not read.
        return 0;
    }
    // runs * min_mean_run_length <= cardinality  ⇔  runs <= cardinality / min_mean_run_length
    auto const max_runs{ cardinality / min_mean_run_length };
    auto const runs{
        chunk.holds_array()
            ? [ & ] {
                  auto const values{ chunk.as_array().values };
                  return detail::run_count_from_sorted_values<layout_type>( { values.data(), values.size() }, max_runs + 1U );
              }()
            : detail::run_count_from_bitset_words<layout_type>(
                  std::span<std::uint64_t const>{ chunk.as_bitset().words.as_array() },
                  max_runs + 1U
              )
    };
    return runs <= max_runs ? runs : 0;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::run_encode_if_run_shaped( handle_type & chunk, std::size_t const min_mean_run_length ) noexcept( detail::allocation_failure_terminates ) {
    auto const run_count{ run_shaped_run_count( chunk, min_mean_run_length ) };
    if ( run_count == 0 ) {
        return;
    }
    auto const & source{ std::as_const( chunk ) };
    if ( source.holds_array() ) {
        auto const values{ source.as_array().values };
        chunk = detail::run_handle_from_counted_values<layout_type, CowPolicy>( { values.data(), values.size() }, run_count );
        return;
    }
    chunk = detail::run_handle_from_counted_words<layout_type, CowPolicy>(
        std::span<std::uint64_t const>{ source.as_bitset().words.as_array() },
        run_count,
        detail::container_size( source )
    );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::optimize_run_shaped( std::size_t const min_mean_run_length ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        // A chunk of fewer keys than the bar has fewer than one run per bar: its handle answers without its payload.
        if ( unchanged_while_shared( [ this, min_mean_run_length ] {
            return std::ranges::none_of( std::as_const( chunks_ ).slots(), [ min_mean_run_length ]( handle_type const & slot ) {
                return detail::container_size( slot ) >= min_mean_run_length && run_shaped_run_count( slot, min_mean_run_length ) != 0;
            } );
        } ) ) {
            return;
        }
    }
    for ( auto & slot : chunks_.slots() ) {
        // A chunk of fewer keys than the bar is passed over on its handle alone.
        if ( detail::container_size( slot ) >= min_mean_run_length ) {
            run_encode_if_run_shaped( slot, min_mean_run_length );
        }
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::optimize_run_shaped( std::size_t const min_mean_run_length, touched_chunks const & touched ) const noexcept( detail::allocation_failure_terminates ) {
    // A bitmap that is published is not in the middle of a lazy fold, and a const call cannot end one.
    assert( !counts_deferred() );
    if constexpr ( table_sharing ) {
        // The table may be shared with copies (a reader's snapshot): it is made this bitmap's own at the first chunk
        // that is encoded, and the copies keep the table they hold. That writes this object's own table fields, under
        // the contract above (the object is not defined const).
        FRSR_ROARING_WRITE_SCOPE;
        auto & store{ const_cast<chunk_store_type &>( chunks_ ) };
        bool unique{ !store.must_unshare() };
        auto at{ chunks_.begin() };
        for ( auto const chunk : touched.chunks_ ) {
            at = chunks_.lower_bound( chunk, at );
            if ( at == chunks_.end() ) {
                break;
            }
            if ( chunks_.key( at ) != chunk || run_shaped_run_count( chunks_.slot( at ), min_mean_run_length ) == 0 ) {
                continue;
            }
            if ( !unique ) [[unlikely]] {
                store.make_unique();
                unique = true;
            }
            // Replacing the handle moves nothing in the table, nor does the detach: the cursor stays valid.
            run_encode_if_run_shaped( store.writable_slot( at ), min_mean_run_length );
        }
        return;
    }
    auto at{ chunks_.begin() };
    for ( auto const chunk : touched.chunks_ ) {
        at = chunks_.lower_bound( chunk, at );
        if ( at == chunks_.end() ) {
            break;
        }
        if ( chunks_.key( at ) != chunk ) {
            continue;
        }
        // Replacing the handle moves nothing in the table: the cursor stays valid.
        run_encode_if_run_shaped( const_cast<chunk_store_type &>( chunks_ ).writable_slot( at ), min_mean_run_length );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::touched_chunks::push( chunk_type const chunk ) noexcept( detail::allocation_failure_terminates ) {
    if ( chunks_.empty() || chunks_.back() != chunk ) {
        chunks_.push_back( chunk );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::touched_chunks::merge( std::size_t const old_size ) noexcept {
    // Keys landing above the previous last one (the common case) are already in place. Equal ones were not appended.
    if ( old_size == 0 || old_size == chunks_.size() || chunks_[ old_size - 1 ] < chunks_[ old_size ] ) {
        return;
    }
    auto const first{ chunks_.begin() };
    std::inplace_merge( first, first + static_cast<std::ptrdiff_t>( old_size ), chunks_.end() );
    chunks_.erase( std::unique( first, chunks_.end() ), chunks_.end() );
}

FRSR_ROARING_BITMAP_TEMPLATE
template <typename Append>
void FRSR_ROARING_BITMAP::touched_chunks::append_and_merge( Append const & append ) noexcept( detail::allocation_failure_terminates ) {
    auto const old_size{ chunks_.size() };
    try {
        append();
    } catch ( ... ) {
        // Shrinking never allocates: the set is what it was before the add.
        chunks_.resize( old_size );
        throw;
    }
    merge( old_size );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::touched_chunks::add_values( std::span<key_type const> const sorted_values ) noexcept( detail::allocation_failure_terminates ) {
    assert( std::ranges::is_sorted( sorted_values ) );
    append_and_merge( [ & ] {
        auto const n{ sorted_values.size() };
        auto const chunk_of{ []( key_type const value ) noexcept { return layout_type::chunk_key( value ); } };
        // One gallop per chunk, to the first value past it.
        for ( std::size_t at{ 0 }; at < n; ) {
            auto const chunk{ chunk_of( sorted_values[ at ] ) };
            push( chunk );
            at = detail::gallop_forward<true>( sorted_values.data(), at, n, chunk, chunk_of );
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::touched_chunks::add_range( key_type const first, key_type const last ) noexcept( detail::allocation_failure_terminates ) {
    assert( first <= last );
    append_and_merge( [ & ] {
        auto const last_chunk{ layout_type::chunk_key( last ) };
        // Stops at the last chunk before incrementing: a range ending in the final chunk of the key domain must not wrap.
        for ( auto chunk{ layout_type::chunk_key( first ) };; ++chunk ) {
            push( chunk );
            if ( chunk == last_chunk ) {
                break;
            }
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::touched_chunks::add_chunks_of( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) {
    append_and_merge( [ & ] {
        for ( auto at{ other.chunks_.begin() }; at != other.chunks_.end(); ++at ) {
            push( other.chunks_.key( at ) );
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::optimize_for_speed( std::uint16_t const threshold ) noexcept( detail::allocation_failure_terminates ) {
    promote_large_arrays( threshold );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::make_fast_container_from_scratch_reusing( detail::chunk_store<layout_type, CowPolicy> & store, detail::small_array_values<low_type> const & values ) -> handle_type {
    if constexpr ( supports_bitset_container ) {
        if ( values.size() >= array_to_bitset_threshold ) {
            return detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>(
                { values.data(), values.size() },
                store.take_retired( detail::container_kind::bitset )
            );
        }
    }
    auto dst{ store.take_retired( detail::container_kind::array ) };
    if ( !dst.spilled() || values.empty() ) [[unlikely]] {
        return handle_type::make_array_from_sorted( { values.data(), values.size() } );
    }
    auto const count{ static_cast<std::uint32_t>( values.size() ) };
    dst.template ensure_payload_capacity<low_type>( count );
    std::memcpy( dst.template payload_data<low_type>(), values.data(), std::size_t{ count } * sizeof( low_type ) );
    dst.set_count( count );
    dst.set_cardinality( count );
    dst.set_endpoints( values.front(), values.back() );
    return dst;
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::make_array_union_container_reusing( detail::chunk_store<layout_type, CowPolicy> & store, detail::array_cref<layout_type, CowPolicy> const lhs, detail::array_cref<layout_type, CowPolicy> const rhs, detail::small_array_values<low_type> & scratch ) -> handle_type {
    if ( lhs.values.size() + rhs.values.size() < array_to_bitset_threshold ) {
        handle_type result_handle{ store.take_retired( detail::container_kind::array ) };
        auto result_array{ result_handle.as_array() };
        detail::union_array_array_to_vector<layout_type>( lhs, rhs, result_array.values );
        if ( !lhs.values.empty() && !rhs.values.empty() ) [[likely]] {
            // The ends of a union are the ends of its sides.
            result_array.sync_header( std::min( lhs.values.front(), rhs.values.front() ), std::max( lhs.values.back(), rhs.values.back() ) );
        } else {
            result_array.sync_header();
        }
        return result_handle;
    }
    if constexpr ( supports_bitset_container ) {
        // The union may still fall below the limit (shared values): demote, as the reference does.
        auto result{ detail::bitset_handle_from_array_union<layout_type, CowPolicy>( lhs, rhs, store.take_retired( detail::container_kind::bitset ) ) };
        demote_sparse_bitset( result, store );
        return result;
    } else {
        detail::union_array_array_to_vector<layout_type>( lhs, rhs, scratch );
        return make_fast_container_from_scratch_reusing( store, scratch );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::make_container_from_words_for_policy( detail::word_array<layout_type> const & words ) -> handle_type {
    auto container{ detail::make_container_from_words<layout_type, CowPolicy, RunSelectionPolicy>(
        words,
        array_to_bitset_threshold
    ) };
    if constexpr ( uses_default_container_set ) {
        return container;
    } else {
        return optimize_container_for_policy( std::move( container ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
template <detail::difference_form Form>
auto FRSR_ROARING_BITMAP::combine_containers_for_policy( handle_type const & lhs, handle_type const & rhs, detail::set_operation const op ) -> handle_type {
    auto container{ detail::combine_containers<layout_type, CowPolicy, RunSelectionPolicy, Form>(
        lhs,
        rhs,
        array_to_bitset_threshold,
        op
    ) };
    if constexpr ( uses_default_container_set ) {
        return container;
    } else {
        return optimize_container_for_policy( std::move( container ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::combine_bitset_bitset_for_policy( detail::bitset_cref<layout_type, CowPolicy> const lhs, detail::bitset_cref<layout_type, CowPolicy> const rhs, detail::set_operation const op, handle_type && reuse ) -> handle_type {
    auto container{ detail::block_for_bitset_result<layout_type, CowPolicy>( std::move( reuse ) ) };
    detail::combine_bitset_bitset_into<layout_type, CowPolicy>( lhs, rhs, op, container );
    if constexpr ( uses_default_container_set ) {
        return container;
    } else {
        return optimize_container_for_policy( std::move( container ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::intersect_run_bitset_for_policy( detail::run_cref<layout_type, CowPolicy> const runs, detail::bitset_cref<layout_type, CowPolicy> const bitset, handle_type && reuse ) -> handle_type {
    auto container{ detail::block_for_bitset_result<layout_type, CowPolicy>( std::move( reuse ) ) };
    detail::intersect_run_bitset_into<layout_type, CowPolicy>( runs, bitset, container );
    if constexpr ( uses_default_container_set ) {
        return container;
    } else {
        return optimize_container_for_policy( std::move( container ) );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::apply_closed_range_operation( key_type const begin_value, key_type const end_value, detail::range_operation const operation ) {
    settle_counts();
    if ( begin_value > end_value ) {
        return;
    }
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this, begin_value, end_value, operation ] {
            auto const range{ key_range::closed( begin_value, end_value ) };
            switch ( operation ) {
                case detail::range_operation::add:    return is_superset_of( range );
                case detail::range_operation::remove: return !intersects( range );
                default:                              return false;   // a flip of a non-empty range changes the bitmap
            }
        } ) ) {
            return;
        }
    }

    auto current{ begin_value };
    while ( true ) {
        if constexpr ( detail::chunk_store<layout_type, CowPolicy>::wide ) {
            // A removal visits the chunks held, not every chunk of the range, of which there can be 2^48.
            if ( operation == detail::range_operation::remove ) {
                auto const next{ chunks_.lower_bound( layout_type::chunk_key( current ) ) };
                if ( next == chunks_.end() ) {
                    return;
                }
                current = std::max( current, layout_type::compose( chunks_.key( next ), low_type{ 0 } ) );
                if ( current > end_value ) {
                    return;
                }
            }
        }
        auto const chunk{ layout_type::chunk_key( current ) };
        auto const low_begin{ layout_type::low_key( current ) };
        auto const chunk_end_value{ layout_type::compose( chunk, std::numeric_limits<low_type>::max() ) };
        auto const segment_end_value{ std::min( end_value, chunk_end_value ) };
        auto const low_end{ layout_type::low_key( segment_end_value ) };
        apply_chunk_range_operation( chunk, low_begin, low_end, operation );

        if ( segment_end_value == end_value || segment_end_value == std::numeric_limits<key_type>::max() ) {
            break;
        }
        current = static_cast<key_type>( segment_end_value + 1 );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::apply_chunk_range_operation( chunk_type const chunk, low_type const low_begin, low_type const low_end, detail::range_operation const operation ) {
    auto at{ chunks_.lower_bound( chunk ) };
    if ( at == chunks_.end() || chunks_.key( at ) != chunk ) {
        if ( operation == detail::range_operation::remove ) { return; }
        auto added{ detail::apply_range_to_container<layout_type, CowPolicy, RunSelectionPolicy>( handle_type{}, low_begin, low_end, operation, array_to_bitset_threshold ) };
        if constexpr ( !uses_default_container_set ) {
            added = optimize_container_for_policy( std::move( added ) );
        }
        auto const count{ static_cast<size_type>( detail::container_size( added ) ) };
        chunks_.insert( at, chunk, std::move( added ) );   // counted once it is in: an insertion that fails adds nothing
        size_ += count;
        return;
    }

    {
        auto & slot{ chunks_.slot( at ) };
        size_reconciliation const counted{ size_, slot };   // a conversion into a container set of its own can fail with the range applied
        if ( operation != detail::range_operation::flip && slot.holds_run() && slot.cardinality() != 0 ) {
            detail::apply_range_to_runs( slot, low_begin, low_end, operation, array_to_bitset_threshold );   // the container stays in its slot
        } else {
            slot = detail::apply_range_to_container<layout_type, CowPolicy, RunSelectionPolicy>( std::move( slot ), low_begin, low_end, operation, array_to_bitset_threshold );
        }
        if constexpr ( !uses_default_container_set ) {
            slot = optimize_container_for_policy( std::move( slot ) );
        }
    }
    if ( detail::container_size( chunks_.slot( at ) ) == 0 ) {
        chunks_.erase( at );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::add_many_unsorted( std::span<key_type const> const values ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this, values ] { return holds_all( values ); } ) ) {
            return;
        }
    }
    if ( try_add_many_single_chunk_dense( values ) ) {
        return;
    }
    detail::heap_vector<key_type> sorted_values;
    sorted_values.reserve( static_cast<std::uint32_t>( values.size() ) );
    for ( auto const value : values ) {
        sorted_values.push_back( value );
    }
    std::ranges::sort( sorted_values );
    if ( empty() ) {
        add_sorted_many( sorted_values );
    } else {
        add_many_sorted( sorted_values );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::remove_many_unsorted( std::span<key_type const> const values ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ this, values ] { return !holds_any( values ); } ) ) {
            return;
        }
    }
    detail::heap_vector<key_type> sorted_values;
    sorted_values.reserve( static_cast<std::uint32_t>( values.size() ) );
    for ( auto const value : values ) {
        sorted_values.push_back( value );
    }
    std::ranges::sort( sorted_values );
    remove_many_sorted( sorted_values );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::operator|=( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) -> bitmap & {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        // A bitmap that holds the chunk table of the other holds its keys.
        if ( shares_storage_with( other ) ) {
            return *this;
        }
        // Otherwise the union is made in place, on a table of its own (union_merge makes it), as a union with a copy
        // always was, unless table_sharing_policy::union_checks_first asks first whether it adds anything.
        if constexpr ( detail::table_sharing_policy::union_checks_first ) {
            if ( unchanged_while_shared( [ this, &other ] { return other.is_subset_of( *this ); } ) ) {
                return *this;
            }
        }
    }
    return union_merge<false>( other );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::operator&=( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) -> bitmap & {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if ( shares_storage_with( other ) ) {
            return *this;
        }
        if ( chunks_.shared() ) [[unlikely]] {
            return combine_while_shared<detail::set_operation::bit_and>( other );
        }
    }
    return combine<detail::set_operation::bit_and, true>( other, nullptr );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::operator-=( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) -> bitmap & {
    return subtract_as<detail::difference_form::reference>( other );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::subtract_keeping_runs( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) -> bitmap & {
    return subtract_as<detail::difference_form::keep_runs>( other );
}

FRSR_ROARING_BITMAP_TEMPLATE
template <detail::difference_form Form>
auto FRSR_ROARING_BITMAP::subtract_as( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) -> bitmap & {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    if constexpr ( table_sharing ) {
        if ( shares_storage_with( other ) ) {
            clear();
            return *this;
        }
        // table_sharing_policy::subtract_checks_first: whether the two intersect is asked first, and the table is made
        // this bitmap's own (combine) only when they do; otherwise the difference is built aside.
        if constexpr ( detail::table_sharing_policy::subtract_checks_first ) {
            if ( unchanged_while_shared( [ this, &other ] { return !intersects( other ); } ) ) {
                return *this;
            }
        } else {
            if ( chunks_.shared() ) [[unlikely]] {
                return combine_while_shared<detail::set_operation::bit_andnot, Form>( other );
            }
        }
    }
    return combine<detail::set_operation::bit_andnot, true, Form>( other, nullptr );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_cardinality( bitmap const & other ) const -> size_type {
    return detail::interop_engine<bitmap>::and_cardinality( *this, other );
}

FRSR_ROARING_BITMAP_TEMPLATE
bool FRSR_ROARING_BITMAP::is_subset_of( bitmap const & other ) const {
    return detail::interop_engine<bitmap>::is_subset_of( *this, other );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::interop_mutate( detail::interop_op const op, detail::operand_view const & operand ) noexcept( detail::allocation_failure_terminates ) {
    using engine = detail::interop_engine<bitmap>;
    detail::with_operand<bitmap>( operand, [ & ]( auto const & concrete ) {
        switch ( op ) {
            case detail::interop_op::and_with:    engine::and_with   ( *this, concrete ); return;
            case detail::interop_op::or_with:     engine::or_with    ( *this, concrete ); return;
            case detail::interop_op::andnot_with: engine::andnot_with( *this, concrete ); return;
            case detail::interop_op::xor_with:    engine::xor_with   ( *this, concrete ); return;
            default: std::unreachable();
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::interop_count( detail::interop_op const op, detail::operand_view const & operand ) const -> size_type {
    using engine = detail::interop_engine<bitmap>;
    return detail::with_operand<bitmap>( operand, [ & ]( auto const & concrete ) -> size_type {
        return op == detail::interop_op::and_cardinality ? engine::and_cardinality( *this, concrete ) : engine::xor_cardinality( *this, concrete );
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
bool FRSR_ROARING_BITMAP::interop_test( detail::interop_op const op, detail::operand_view const & operand ) const {
    using engine = detail::interop_engine<bitmap>;
    return detail::with_operand<bitmap>( operand, [ & ]( auto const & concrete ) -> bool {
        switch ( op ) {
            case detail::interop_op::intersects:     return engine::intersects    ( *this, concrete );
            case detail::interop_op::is_subset_of:   return engine::is_subset_of  ( *this, concrete );
            case detail::interop_op::is_superset_of: return engine::is_superset_of( *this, concrete );
            case detail::interop_op::equals:         return engine::equals        ( *this, concrete );
            default: std::unreachable();
        }
    } );
}

FRSR_ROARING_BITMAP_TEMPLATE
bool FRSR_ROARING_BITMAP::intersects_sorted( std::span<key_type const> const keys ) const noexcept {
    return detail::interop_engine<bitmap>::intersects( *this, sorted_keys{ keys } );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::and_many_emit_blocks( handle_type const & acc, chunk_type const chunk, block_sink const & f ) -> void {
    constexpr std::size_t block{ and_many_block_values };
    constexpr bool        vector_decode{ std::is_same_v<key_type, std::uint32_t> };
    constexpr std::size_t slice_words{ vector_decode ? 64U : 4U };
    constexpr std::size_t capacity{ slice_words * 64U + block + 64U };  // a slice's values, the carry, and the extractor's slack
    auto const base{ layout_type::compose( chunk, 0 ) };
    FRSR_ROARING_INDETERMINATE std::array<key_type, capacity> buffer;
    if ( acc.holds_array() ) {
        auto const & values{ acc.as_array().values };
        auto const   n{ static_cast<std::size_t>( values.size() ) };
        for ( std::size_t at{ 0 }; at < n; at += block ) {
            auto const m{ std::min( block, n - at ) };
            for ( std::size_t j{ 0 }; j < m; ++j ) {
                buffer[ j ] = base + static_cast<key_type>( values[ at + j ] );
            }
            f( std::span<key_type const>{ buffer.data(), m } );
        }
    } else if ( acc.holds_run() ) {
        // only a lone operand's own container reaches here: the walk expands a run seed
        std::size_t fill{ 0 };
        for ( auto const & run : acc.as_run().runs ) {
            auto value    { static_cast<std::uint32_t>( run.begin ) };
            auto remaining{ static_cast<std::size_t>( run.end - run.begin ) + 1U };
            while ( remaining != 0 ) {
                auto const n{ std::min( remaining, block - fill ) };
                for ( std::size_t j{ 0 }; j < n; ++j ) {
                    buffer[ fill + j ] = base + static_cast<key_type>( value + j );
                }
                fill      += n;
                value     += static_cast<std::uint32_t>( n );
                remaining -= n;
                if ( fill == block ) {
                    f( std::span<key_type const>{ buffer.data(), block } );
                    fill = 0;
                }
            }
        }
        if ( fill != 0 ) {
            f( std::span<key_type const>{ buffer.data(), fill } );
        }
    } else {
        auto const & words{ acc.as_bitset().words.as_array() };
        std::size_t fill{ 0 };
        for ( std::size_t w{ 0 }; w < layout_type::word_count; w += slice_words ) {
            auto const slice_base{ base + static_cast<key_type>( w << 6U ) };
            key_type * out{ buffer.data() + fill };
            if constexpr ( vector_decode ) {
                out = detail::extract_setbits_uint32( words.data() + w, slice_words, out, buffer.data() + capacity, slice_base );
            } else {
                for ( std::size_t k{ 0 }; k < slice_words; ++k ) {
                    auto word{ words[ w + k ] };
                    auto const word_base{ slice_base + static_cast<key_type>( k << 6U ) };
                    while ( word != 0 ) {
                        *out++ = word_base + static_cast<key_type>( std::countr_zero( word ) );
                        word &= word - 1U;
                    }
                }
            }
            fill = static_cast<std::size_t>( out - buffer.data() );
            std::size_t at{ 0 };
            for ( ; fill - at >= block; at += block ) {
                f( std::span<key_type const>{ buffer.data() + at, block } );
            }
            if ( at != 0 ) {
                std::copy( buffer.begin() + at, buffer.begin() + fill, buffer.begin() );
                fill -= at;
            }
        }
        if ( fill != 0 ) {
            f( std::span<key_type const>{ buffer.data(), fill } );
        }
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::demote_sparse_bitset( handle_type & container, chunk_store_type & store ) -> void {
    // A bitset that stays one pays for this test alone.
    if ( container.holds_bitset() && container.cardinality() < array_to_bitset_threshold ) {
        demote_bitset( container, store );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::demote_bitset( handle_type & container, chunk_store_type & store ) -> void {
    auto const cardinality{ container.cardinality() };
    if ( cardinality == 0 ) {
        store.try_retire( std::move( container ) );
        container = handle_type{};
    } else {
        auto array{ detail::array_from_bitset<layout_type, CowPolicy>(
            std::as_const( container ).as_bitset(),
            cardinality,
            store.take_retired( detail::container_kind::array )
        ) };
        store.try_retire( std::move( container ) );
        container = std::move( array );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
template <typename Store>
auto FRSR_ROARING_BITMAP::intersect_run_bitset_by_coverage( handle_type const & run_side, handle_type const & bitset_side, Store & store ) -> handle_type {
    auto const run_cardinality{ detail::container_size( run_side ) };
    switch ( detail::run_bitset_form_of<layout_type>( run_side.as_run().runs.size(), run_cardinality, array_to_bitset_threshold ) ) {
        case detail::run_bitset_form::dense_runs: {
            // Runs covering at least half the domain (incl. the full-domain run — CRoaring's run_container_is_full
            // short-circuit): clone the bitset payload and clear only the gaps, with the cardinality maintained by
            // subtraction. The masked fill costs per covered word, this form per gap word plus one 8 KB copy; measured
            // on 64 runs the two tie at half coverage and this form wins 40 % at three quarters.
            auto container{ detail::block_for_bitset_result<layout_type, CowPolicy>( store.take_retired( detail::container_kind::bitset ) ) };
            detail::intersect_run_bitset_dense_runs_into<layout_type, CowPolicy>( run_side.as_run(), bitset_side.as_bitset(), detail::container_size( bitset_side ), container );
            if constexpr ( uses_default_container_set ) {
                return container;
            } else {
                return optimize_container_for_policy( std::move( container ) );
            }
        }
        case detail::run_bitset_form::sparse:
            // Sparse runs (result ⊆ runs, guaranteed under the array threshold): extract directly into an array — the
            // full-block fill reads/writes all words regardless of run coverage.
            return detail::intersect_run_bitset_sparse<layout_type, CowPolicy>(
                run_side.as_run(),
                bitset_side.as_bitset(),
                static_cast<std::uint32_t>( std::min( run_cardinality, detail::container_size( bitset_side ) ) ),
                store.take_retired( detail::container_kind::array )
            );
        case detail::run_bitset_form::clone_and_recount: {
            // Many runs covering 3/16 to 7/16 of the domain: clone, clear the gaps and recount once. The masked fill grows
            // with the covered words (a mask setup, a store and a popcount each, per run); this form costs a block copy, the
            // gap stores and one vector recount, flat across that range. Below it the fill's covered words cost less than
            // the copy and recount, and on 64 runs the per-gap clears of this form lose from 7/16 on; from half coverage
            // the subtracting clone above serves.
            auto container{ detail::intersect_run_bitset_clone_and_recount<layout_type, CowPolicy>(
                run_side.as_run(),
                bitset_side.as_bitset(),
                detail::block_for_bitset_result<layout_type, CowPolicy>( store.take_retired( detail::container_kind::bitset ) )
            ) };
            if constexpr ( uses_default_container_set ) {
                return container;
            } else {
                return optimize_container_for_policy( std::move( container ) );
            }
        }
        case detail::run_bitset_form::masked_fill:
            break;
    }
    // Dense runs: materialize into a (retired or fresh) bitset. NOT demoted: chained folds keep re-intersecting
    // runs against the SAME accumulator, and a demoted array accumulator loses the dense word-masked arm on every
    // subsequent pair.
    return intersect_run_bitset_for_policy(
        run_side.as_run(),
        bitset_side.as_bitset(),
        store.take_retired( detail::container_kind::bitset )
    );
}

// ---- point operations: a single value added to, or looked up in, a bitmap ----

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::contains_bulk( bulk_context & ctx, key_type const value ) const noexcept -> bool {
    auto const chunk{ layout_type::chunk_key( value ) };
    auto const low  { layout_type::low_key( value ) };
    if ( ctx.slot != nullptr && ctx.generation == chunks_.generation() ) [[likely]] {
        if ( ctx.chunk == chunk ) {
            return detail::container_contains( *ctx.slot, low );
        }
        if ( try_adjacent_chunk( chunk, ctx.at ) ) {
            ctx.chunk           = chunk;
            ctx.slot            = &chunks_.slot( ctx.at );
            ctx.payload_private = false;
            return detail::container_contains( *ctx.slot, low );
        }
    }
    auto const at{ lower_bound_outlined( chunk ) };
    if ( at == chunks_.end() || chunks_.key( at ) != chunk ) {
        ctx.reset();
        return false;
    }
    ctx.chunk           = chunk;
    ctx.at              = at;
    ctx.slot            = &chunks_.slot( at );
    ctx.generation      = chunks_.generation();
    ctx.payload_private = false;
    return detail::container_contains( *ctx.slot, low );
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::contains_outside_range( const_bulk_context & ctx, key_type const value ) const noexcept -> bool {
    auto const chunk{ layout_type::chunk_key( value ) };
    auto const low  { layout_type::low_key( value ) };
    if ( ctx.slot == nullptr || ctx.chunk != chunk ) {
        auto const adjacent{ ctx.slot != nullptr && try_adjacent_chunk( chunk, ctx.at ) };
        auto const at      { adjacent ? ctx.at : lower_bound_outlined( chunk ) };
        if ( !adjacent && ( at == chunks_.end() || chunks_.key( at ) != chunk ) ) {
            ctx.slot  = nullptr;
            ctx.words = nullptr;
#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
            return ctx.keep(
                at == chunks_.begin() ? key_type{ 0 }                         : static_cast<key_type>( layout_type::compose( chunks_.key( chunks_.prev( at ) ), layout_type::low_mask ) + 1 ),
                at == chunks_.end  () ? std::numeric_limits<key_type>::max() : static_cast<key_type>( layout_type::chunk_base( chunks_.key( at ) ) - 1 ),
                false
            );
#else
            return false;
#endif
        }
        ctx.chunk = chunk;
        ctx.at    = at;
        ctx.slot  = &chunks_.slot( at );
        ctx.words = nullptr;
        if ( ctx.slot->kind() == detail::container_kind::bitset ) {
            // The range of another container the context may still hold stays true.
            auto const bitset{ ctx.slot->as_bitset() };
            ctx.words = bitset.words.begin();
            return bitset.contains( low );
        }
    }
#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
    auto const range{ detail::container_membership_range( *ctx.slot, low ) };
    return ctx.keep( layout_type::compose( chunk, range.first ), layout_type::compose( chunk, range.last ), range.present );
#else
    return detail::container_contains( *ctx.slot, low );
#endif
}

FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::add_bulk( bulk_context & ctx, key_type const value ) noexcept( detail::allocation_failure_terminates ) -> bool {
    FRSR_ROARING_WRITE_SCOPE;
    auto const chunk{ layout_type::chunk_key( value ) };
    if ( ctx.slot != nullptr && ctx.generation == chunks_.generation() && ctx.chunk == chunk && ( !table_sharing || context_writes( ctx ) ) ) [[likely]] {
        assert( !chunks_.must_unshare() && "a copy was taken while a context on the bitmap was alive" );
        chunks_.note_change();   // the container is reached through the context, not through the table
        // The context was filled from this (non-const) bitmap, whose slots are not const.
        auto       & slot{ const_cast<handle_type &>( *ctx.slot ) };
        auto const   low { layout_type::low_key( value ) };
        // The common hit is an in-order append into a private array: one
        // inline lane, as the reference's is, before the kind dispatch.
        if ( ctx.payload_private && slot.holds_array() ) [[likely]] {
            if ( detail::as_array_already_private( slot ).try_append( low ) ) [[likely]] {
                ++size_;
                promote_if_needed( slot );
                return true;
            }
        }
        auto const added{
            ctx.payload_private
                ? detail::container_add_already_private( slot, low )
                : detail::container_add               ( slot, low )
        };
        if ( !added ) { return false; }
        ctx.payload_private = true;
        ++size_;
        promote_if_needed( slot );
        return true;
    }
    return add_impl( value, &ctx );
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::promote_array( handle_type & slot ) {
    if constexpr ( supports_bitset_container ) {
        // [croaring-ref] deps/croaring/include/roaring/roaring.h: array→bitset promotion concept
        // std::as_const avoids an unneeded write-barrier clone under a
        // refcounted CowPolicy: slot is about to be wholly replaced below.
        auto const values{ std::as_const( slot ).as_array().values };
        slot = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
    } else {
        slot = optimize_container_for_policy( std::move( slot ) );
    }
}

} // namespace frsr::roaring

#include "union_of_many.hpp"

#undef FRSR_ROARING_BITMAP_TEMPLATE
#undef FRSR_ROARING_BITMAP
