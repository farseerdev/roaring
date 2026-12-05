#pragma once

// The container-level members of interop_engine (see interop.hpp). The engine's walks over an operand are templates
// that a program instantiates for an operand type of its own; everything they call below that, which touches the
// containers and the chunk table, is defined here and compiled into the library for the bitmaps it holds. This header
// is internal to the library: only src/ files and the tests that instantiate other bitmaps include it.

#include <frsr/roaring/bitmap.hpp>
#include <frsr/roaring/container_ops.hpp>

namespace frsr::roaring::detail {

template <typename Bitmap>
auto interop_engine<Bitmap>::combine_with_kernel( Bitmap & self, handle_type const & lhs, handle_type const & rhs, set_operation const op, handle_type & out ) -> bool {
    if constexpr ( Bitmap::uses_default_container_set ) {
        auto & store{ self.chunks_ };
        bool const intersection{ op == set_operation::bit_and };
        auto const finish_array{ [ & ]( handle_type & result, auto & values ) {
            if ( values.empty() ) { result = handle_type{}; } else { result.as_array().sync_header(); }
            out = std::move( result );
        } };
        if ( lhs.holds_array() && rhs.holds_array() ) {
            auto result{ store.take_retired( container_kind::array ) };
            auto result_array{ result.as_array() };
            if ( intersection ) { combine_array_array_into<layout_type>( lhs.as_array(), rhs.as_array(), op, result_array.values ); }
            else                { difference_array_array_to_vector<layout_type>( lhs.as_array(), rhs.as_array(), result_array.values ); }
            finish_array( result, result_array.values );
            return true;
        }
        // an array against a bitset: the array's values that are (not) in the bitset
        if ( ( lhs.holds_array() && rhs.holds_bitset() ) || ( intersection && lhs.holds_bitset() && rhs.holds_array() ) ) {
            auto const & array_side { lhs.holds_array() ? lhs : rhs };
            auto const & bitset_side{ lhs.holds_array() ? rhs : lhs };
            auto result{ store.take_retired( container_kind::array ) };
            auto result_array{ result.as_array() };
            filter_array_bitset_into<layout_type>( array_side.as_array(), bitset_side.as_bitset(), intersection, result_array.values );
            finish_array( result, result_array.values );
            return true;
        }
        if ( intersection && ( ( lhs.holds_array() && rhs.holds_run() ) || ( lhs.holds_run() && rhs.holds_array() ) ) ) {
            auto const & array_side{ lhs.holds_array() ? lhs : rhs };
            auto const & run_side  { lhs.holds_array() ? rhs : lhs };
            auto result{ store.take_retired( container_kind::array ) };
            auto result_array{ result.as_array() };
            filter_array_run_into<layout_type>( array_side.as_array(), run_side.as_run(), result_array.values );
            finish_array( result, result_array.values );
            return true;
        }
        if ( lhs.holds_bitset() && rhs.holds_bitset() ) {
            out = Bitmap::combine_bitset_bitset_for_policy( lhs.as_bitset(), rhs.as_bitset(), op, store.take_retired( container_kind::bitset ) );
            return true;
        }
        if ( intersection && ( ( lhs.holds_run() && rhs.holds_bitset() ) || ( lhs.holds_bitset() && rhs.holds_run() ) ) ) {
            auto const & run_side   { lhs.holds_run() ? lhs : rhs };
            auto const & bitset_side{ lhs.holds_run() ? rhs : lhs };
            out = Bitmap::intersect_run_bitset_by_coverage( run_side, bitset_side, store );
            return true;
        }
    }
    (void)self; (void)lhs; (void)rhs; (void)op; (void)out;
    return false;
}

template <typename Bitmap>
auto interop_engine<Bitmap>::combine( Bitmap & self, handle_type const & lhs, handle_type const & rhs, set_operation const op, bool const and_demotes ) -> handle_type {
    handle_type result;
    if ( op == set_operation::bit_or || !combine_with_kernel( self, lhs, rhs, op, result ) ) {
        // The operands of an interop call (keys, ranges, views, streams) are not the bitmap-against-bitmap
        // difference: a run container that an array is taken out of keeps its runs, as remove_many_sorted does.
        result = Bitmap::template combine_containers_for_policy<difference_form::keep_runs>( lhs, rhs, op );
    }
    if ( demotes_sparse_result( op, and_demotes ) ) { Bitmap::demote_sparse_bitset( result, self.chunks_ ); }
    assert( result.payload_is_unshared() && !result.shares_payload_with( lhs ) && !result.shares_payload_with( rhs ) && "a combine result aliases its operand" );
    return result;
}

template <typename Bitmap>
auto interop_engine<Bitmap>::combine_into( Bitmap & self, handle_type & slot, handle_type const & piece, set_operation const op, bool const and_demotes ) -> void {
    assert( op != set_operation::bit_or );
    if constexpr ( Bitmap::uses_default_container_set ) {
        if ( slot.payload_is_unshared() ) {
            if ( slot.holds_bitset() ) {
                // the bitset lessened where it lies (by a bitset, or for a difference by an array or runs), then the
                // demotion the operation's rule asks for
                bool lessened{ true };
                if ( piece.holds_bitset() ) {
                    combine_bitset_bitset_inplace<layout_type, cow_policy>( slot.as_bitset(), piece.as_bitset(), op );
                } else if ( op == set_operation::bit_andnot && piece.holds_array() ) {
                    difference_bitset_array_inplace<layout_type, cow_policy>( slot.as_bitset(), piece.as_array() );
                } else if ( op == set_operation::bit_andnot && piece.holds_run() ) {
                    apply_runs_to_bitset_inplace<false, layout_type, cow_policy>( slot.as_bitset(), piece.as_run() );
                } else {
                    lessened = false;
                }
                if ( lessened ) {
                    if ( demotes_sparse_result( op, and_demotes ) ) { Bitmap::demote_sparse_bitset( slot, self.chunks_ ); }
                    return;
                }
            } else if ( slot.holds_array() ) {
                auto const keep_matches{ op == set_operation::bit_and };
                if ( piece.holds_bitset() ) {
                    auto array{ slot.as_array() };
                    filter_array_bitset_inplace<layout_type, cow_policy>( array, piece.as_bitset(), keep_matches );
                    finish_filtered( slot, array );
                    return;
                }
                if ( piece.holds_run() ) {
                    auto array{ slot.as_array() };
                    filter_array_run_inplace<layout_type, cow_policy>( array, piece.as_run(), keep_matches );
                    finish_filtered( slot, array );
                    return;
                }
                if ( op == set_operation::bit_and && piece.holds_array() && std::min( slot.count(), piece.count() ) <= kInplaceIntersectMaxElements ) {
                    intersect_array_array_inplace<layout_type, cow_policy>( slot.as_array(), piece.as_array() );
                    return;
                }
            }
        }
    }
    auto result{ combine( self, slot, piece, op, and_demotes ) };
    self.chunks_.try_retire( std::move( slot ) );   // the payload it leaves is the next pair's result buffer
    slot = std::move( result );
}

template <typename Bitmap>
auto interop_engine<Bitmap>::own( handle_type const & piece ) -> handle_type {
    handle_type result;
    switch ( piece.kind() ) {
        case container_kind::array : result = handle_type::make_array_from_sorted( { piece.as_array().values.data(), piece.as_array().values.size() } ); break;
        case container_kind::bitset: result = handle_type::make_bitset_from_words( piece.as_bitset().words.as_array() ); break;
        case container_kind::run   : result = Bitmap::combine_containers_for_policy( handle_type{}, piece, set_operation::bit_or ); break;
    }
    // a run piece comes back from the combine already settled for the policy
    if constexpr ( !Bitmap::uses_default_container_set ) { if ( !piece.holds_run() ) { result = Bitmap::optimize_container_for_policy( std::move( result ) ); } }
    assert( result.payload_is_unshared() && !result.shares_payload_with( piece ) && "an owned copy aliases its piece" );
    return result;
}

template <typename Bitmap>
auto interop_engine<Bitmap>::any_in_range( handle_type const & slot, low_type const first, low_type const last ) noexcept -> bool {
    switch ( slot.kind() ) {
        case container_kind::array: {
            auto const values{ slot.as_array().values };
            auto const at{ std::lower_bound( values.begin(), values.end(), first ) };
            return at != values.end() && *at <= last;
        }
        case container_kind::run: {
            auto const runs{ slot.as_run().runs };
            auto const at{ std::lower_bound( runs.begin(), runs.end(), first, []( auto const & r, low_type const value ) noexcept { return r.end < value; } ) };
            return at != runs.end() && at->begin <= last;
        }
        case container_kind::bitset: {
            auto const & words{ slot.as_bitset().words };
            auto const first_word{ static_cast<size_type>( first ) >> 6U };
            auto const last_word { static_cast<size_type>( last  ) >> 6U };
            for ( auto w{ first_word }; w <= last_word; ++w ) {
                auto mask{ ~std::uint64_t{ 0 } };
                if ( w == first_word ) { mask &= ~std::uint64_t{ 0 } << ( static_cast<unsigned>( first ) & 63U ); }
                if ( w == last_word  ) { mask &= ~std::uint64_t{ 0 } >> ( 63U - ( static_cast<unsigned>( last ) & 63U ) ); }
                if ( ( words[ w ] & mask ) != 0 ) { return true; }
            }
            return false;
        }
    }
    std::unreachable();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::count_in_range( handle_type const & slot, low_type const first, low_type const last ) noexcept -> size_type {
    switch ( slot.kind() ) {
        case container_kind::array: {
            auto const values{ slot.as_array().values };
            // two independent searches (their latencies overlap); a bound at the end of the chunk's key space needs none
            auto const from{ first == 0 ? values.begin() : std::lower_bound( values.begin(), values.end(), first ) };
            auto const to  { last == std::numeric_limits<low_type>::max() ? values.end() : std::upper_bound( values.begin(), values.end(), last ) };
            return static_cast<size_type>( to - from );
        }
        case container_kind::run: {
            auto const runs{ slot.as_run().runs };
            size_type count{ 0 };
            for ( auto at{ std::lower_bound( runs.begin(), runs.end(), first, []( auto const & r, low_type const value ) noexcept { return r.end < value; } ) };
                  at != runs.end() && at->begin <= last; ++at ) {
                count += static_cast<size_type>( std::min( at->end, last ) - std::max( at->begin, first ) ) + 1U;
            }
            return count;
        }
        case container_kind::bitset: {
            auto const & words{ slot.as_bitset().words };
            auto const first_word{ static_cast<size_type>( first ) >> 6U };
            auto const last_word { static_cast<size_type>( last  ) >> 6U };
            auto const first_mask{ ~std::uint64_t{ 0 } << ( static_cast<unsigned>( first ) & 63U ) };
            auto const last_mask { ~std::uint64_t{ 0 } >> ( 63U - ( static_cast<unsigned>( last ) & 63U ) ) };
            if ( first_word == last_word ) {
                return static_cast<size_type>( std::popcount( words[ first_word ] & first_mask & last_mask ) );
            }
            // the end words are masked, the words between them are counted whole
            auto count{ static_cast<size_type>( std::popcount( words[ first_word ] & first_mask ) ) };
            for ( auto w{ first_word + 1U }; w < last_word; ++w ) {
                count += static_cast<size_type>( std::popcount( words[ w ] ) );
            }
            return count + static_cast<size_type>( std::popcount( words[ last_word ] & last_mask ) );
        }
    }
    std::unreachable();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::and_card( handle_type const & lhs, handle_type const & rhs ) noexcept -> size_type {
    if ( is_single_run( rhs ) ) {
        auto const run{ rhs.as_run().runs.front() };
        return count_in_range( lhs, run.begin, run.end );
    }
    if ( lhs.holds_array() && rhs.holds_array() ) {
        auto const left { lhs.as_array().values };
        auto const right{ rhs.as_array().values };
        auto const * const small{ left.size() <= right.size() ? &left : &right };
        auto const * const large{ left.size() <= right.size() ? &right : &left };
        size_type count{ 0 };
        if ( small->size() * 16 < large->size() ) {
            for ( auto const value : *small ) { count += std::binary_search( large->begin(), large->end(), value ); }
            return count;
        }
#if defined( __SSE4_2__ )
        if constexpr ( std::is_same_v<low_type, std::uint16_t> ) {
            if ( small->size() >= sse42_intersect_min_side ) {
                return intersect_cardinality_array_array_sse42( left.data(), left.size(), right.data(), right.size() );
            }
        }
#elif defined( __ARM_NEON ) && defined( __aarch64__ )
        if constexpr ( std::is_same_v<low_type, std::uint16_t> ) {
            return intersect_cardinality_array_array_neon( left.data(), left.size(), right.data(), right.size() );
        }
#endif
        auto li{ left.begin() };
        auto ri{ right.begin() };
        while ( li != left.end() && ri != right.end() ) {
            count += *li == *ri;
            auto const advance_left { *li <= *ri };
            auto const advance_right{ *ri <= *li };
            li += advance_left;
            ri += advance_right;
        }
        return count;
    }
    return container_intersect_cardinality<layout_type, cow_policy>( lhs, rhs );
}

template <typename Bitmap>
auto interop_engine<Bitmap>::covers_range( handle_type const & slot, low_type const first, low_type const last ) noexcept -> bool {
    auto const length{ static_cast<size_type>( last - first ) + 1U };
    if ( slot.cardinality() < length ) { return false; }
    switch ( slot.kind() ) {
        case container_kind::array: {
            // sorted without repeats: the range is all there iff the value `length - 1` places on is `last`
            auto const values{ slot.as_array().values };
            auto const at{ static_cast<size_type>( std::lower_bound( values.begin(), values.end(), first ) - values.begin() ) };
            return at + length <= values.size() && values[ at ] == first && values[ at + length - 1 ] == last;
        }
        case container_kind::run: {
            auto const runs{ slot.as_run().runs };
            auto const run{ std::lower_bound( runs.begin(), runs.end(), first, []( auto const & r, low_type const value ) noexcept { return r.end < value; } ) };
            return run != runs.end() && run->begin <= first && last <= run->end;
        }
        case container_kind::bitset: {
            auto const & words{ slot.as_bitset().words };
            auto const first_word{ static_cast<size_type>( first ) >> 6U };
            auto const last_word { static_cast<size_type>( last  ) >> 6U };
            for ( auto w{ first_word }; w <= last_word; ++w ) {
                auto mask{ ~std::uint64_t{ 0 } };
                if ( w == first_word ) { mask &= ~std::uint64_t{ 0 } << ( static_cast<unsigned>( first ) & 63U ); }
                if ( w == last_word  ) { mask &= ~std::uint64_t{ 0 } >> ( 63U - ( static_cast<unsigned>( last ) & 63U ) ); }
                if ( ( words[ w ] & mask ) != mask ) { return false; }
            }
            return true;
        }
    }
    std::unreachable();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::covers( handle_type const & slot, handle_type const & piece ) noexcept -> bool {
    if ( piece.cardinality() > slot.cardinality() ) { return false; }
    switch ( piece.kind() ) {
        case container_kind::run:
            for ( auto const & run : piece.as_run().runs ) {
                if ( !covers_range( slot, run.begin, run.end ) ) { return false; }
            }
            return true;
        case container_kind::array:
            for ( auto const value : piece.as_array().values ) {
                if ( !container_contains<layout_type, cow_policy>( slot, value ) ) { return false; }
            }
            return true;
        case container_kind::bitset:
            if ( slot.holds_bitset() ) {
                auto const & mine{ slot.as_bitset().words };
                auto const & theirs{ piece.as_bitset().words };
                for ( size_type w{ 0 }; w < layout_type::word_count; ++w ) {
                    if ( ( theirs[ w ] & ~mine[ w ] ) != 0 ) { return false; }
                }
                return true;
            }
            return and_card( slot, piece ) == piece.cardinality();
    }
    std::unreachable();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::bounds_of( handle_type const & container ) noexcept -> std::pair<low_type, low_type> {
    switch ( container.kind() ) {
        case container_kind::array: { auto const values{ container.as_array().values }; return { values.front(), values.back() }; }
        case container_kind::run  : { auto const runs{ container.as_run().runs }; return { runs.front().begin, runs.back().end }; }
        case container_kind::bitset: {
            auto const & words{ container.as_bitset().words };
            size_type low{ 0 };
            while ( words[ low ] == 0 ) { ++low; }
            size_type high{ layout_type::word_count - 1 };
            while ( words[ high ] == 0 ) { --high; }
            return {
                static_cast<low_type>( low * 64 + static_cast<size_type>( std::countr_zero( words[ low ] ) ) ),
                static_cast<low_type>( high * 64 + 63 - static_cast<size_type>( std::countl_zero( words[ high ] ) ) )
            };
        }
    }
    std::unreachable();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::within( handle_type const & slot, handle_type const & piece ) noexcept -> bool {
    if ( slot.cardinality() > piece.cardinality() ) { return false; }
    if ( piece.holds_run() && piece.count() == 1 ) {
        // one run (an interval): the bounds of the container decide
        auto const run{ piece.as_run().runs.front() };
        auto const [ low, high ]{ bounds_of( slot ) };
        return run.begin <= low && high <= run.end;
    }
    return and_card( slot, piece ) == slot.cardinality();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::flip_piece( handle_type && container, handle_type const & piece ) -> handle_type {
    auto const run{ piece.as_run().runs.front() };
    auto result{ apply_range_to_container<layout_type, cow_policy, typename Bitmap::run_selection_policy>(
        std::move( container ), run.begin, run.end, range_operation::flip, Bitmap::array_to_bitset_threshold ) };
    if constexpr ( !Bitmap::uses_default_container_set ) { result = Bitmap::optimize_container_for_policy( std::move( result ) ); }
    return result;
}

template <typename Bitmap>
auto interop_engine<Bitmap>::and_cardinality_interval( Bitmap const & self, key_range const range ) -> size_type {
    constexpr auto max_key{ static_cast<std::uint64_t>( std::numeric_limits<key_type>::max() ) };
    if ( range.empty() || range.first > max_key ) { return 0; }
    auto const first{ static_cast<key_type>( range.first ) };
    auto const last { static_cast<key_type>( std::min( range.last, max_key ) ) };
    auto const first_chunk{ layout_type::chunk_key( first ) };
    auto const last_chunk { layout_type::chunk_key( last  ) };
    auto const first_low  { layout_type::low_key  ( first ) };
    auto const last_low   { layout_type::low_key  ( last  ) };
    size_type count{ 0 };
    for ( auto at{ self.chunks_.lower_bound( first_chunk ) }; at != self.chunks_.end(); ++at ) {
        auto const key{ self.chunks_.key( at ) };
        if ( last_chunk < key ) { break; }
        auto const & slot{ self.chunks_.slot( at ) };
        auto const begin{ key == first_chunk ? first_low : low_type{ 0 } };
        auto const end  { key == last_chunk  ? last_low  : std::numeric_limits<low_type>::max() };
        count += ( begin == 0 && end == std::numeric_limits<low_type>::max() ) ? size_type{ slot.cardinality() } : count_in_range( slot, begin, end );
    }
    return count;
}

template <typename Bitmap>
auto interop_engine<Bitmap>::is_superset_of_interval( Bitmap const & self, key_range const range ) -> bool {
    constexpr auto max_key{ static_cast<std::uint64_t>( std::numeric_limits<key_type>::max() ) };
    if ( range.empty() || range.first > max_key ) { return true; }
    auto const first{ static_cast<key_type>( range.first ) };
    auto const last { static_cast<key_type>( std::min( range.last, max_key ) ) };
    auto const first_chunk{ layout_type::chunk_key( first ) };
    auto const last_chunk { layout_type::chunk_key( last  ) };
    auto const first_low  { layout_type::low_key  ( first ) };
    auto const last_low   { layout_type::low_key  ( last  ) };
    auto at{ self.chunks_.find( first_chunk ) };
    for ( auto chunk{ first_chunk };; ++chunk ) {
        if ( at == self.chunks_.end() || self.chunks_.key( at ) != chunk ) { return false; }
        auto const & slot{ self.chunks_.slot( at ) };
        auto const begin{ chunk == first_chunk ? first_low : low_type{ 0 } };
        auto const end  { chunk == last_chunk  ? last_low  : std::numeric_limits<low_type>::max() };
        if ( ( begin == 0 && end == std::numeric_limits<low_type>::max() ) ? slot.cardinality() != chunk_capacity : !covers_range( slot, begin, end ) ) { return false; }
        if ( chunk == last_chunk ) { return true; }
        ++at;
    }
}

template <typename Bitmap>
auto interop_engine<Bitmap>::drop_empty_chunks( Bitmap & self ) -> void {
    typename store_type::rewriter rewrite{ self.chunks_ };
    keep_nonempty_chunks( self, rewrite );
}

template <typename Bitmap>
auto interop_engine<Bitmap>::keep_nonempty_chunks( Bitmap & self, typename store_type::rewriter & rewrite ) noexcept -> void {
    for ( auto at{ self.chunks_.begin() }; at != self.chunks_.end(); ++at ) {
        if ( self.chunks_.slot( at ).cardinality() != 0 ) { rewrite.keep( at ); }
    }
    rewrite.finish();
}

template <typename Bitmap>
auto interop_engine<Bitmap>::insert_added( Bitmap & self, std::vector<std::pair<chunk_type, handle_type>> & added ) -> void {
    if ( added.empty() ) { return; }
    if ( added.size() <= 8 ) {
        for ( auto & [ key, container ] : added ) {
            self.chunks_.insert( self.chunks_.lower_bound( key ), key, std::move( container ) );
        }
        return;
    }
    store_type merged;
    merged.reserve( self.chunks_.size() + added.size() );
    auto at{ self.chunks_.begin() };
    std::size_t next{ 0 };
    while ( at != self.chunks_.end() || next != added.size() ) {
        if ( next == added.size() || ( at != self.chunks_.end() && self.chunks_.key( at ) < added[ next ].first ) ) {
            merged.push_back( self.chunks_.key( at ), std::move( self.chunks_.slot( at ) ) );
            ++at;
        } else {
            merged.push_back( added[ next ].first, std::move( added[ next ].second ) );
            ++next;
        }
    }
    self.chunks_ = std::move( merged );
}

// `left = left | right` for the containers of one key.
template <typename Bitmap>
void interop_engine<Bitmap>::union_piece( Bitmap & self, handle_type & slot, handle_type const & piece, small_array_values<low_type> & scratch ) {
    self.union_same_key( self.chunks_, slot, piece, false, scratch );
}

// `slot = slot ^ piece` for the containers of one key.
template <typename Bitmap>
void interop_engine<Bitmap>::xor_piece( Bitmap & self, handle_type & slot, handle_type const & piece ) {
    self.xor_same_key( self.chunks_, slot, piece );
}

template <typename Bitmap>
bool interop_engine<Bitmap>::pieces_intersect( handle_type const & slot, handle_type const & piece ) {
    return container_intersects<layout_type, cow_policy>( slot, piece );
}

} // namespace frsr::roaring::detail

namespace frsr::roaring {

namespace detail {

// Calls f with the operand a view stands for, as one of the operand types the engine understands.
template <typename Bitmap, typename F>
decltype( auto ) with_operand( operand_view const & view, F && f ) {
    using Key = typename Bitmap::key_type;
    switch ( view.shape ) {
        case operand_view::shape_type::bitmap:
            return f( typed_view<Bitmap>{ *static_cast<Bitmap const *>( view.data ) } );
        case operand_view::shape_type::interval:
            return f( view.interval );
        case operand_view::shape_type::bits: {
            std::span<std::uint8_t const> const bytes{ static_cast<std::uint8_t const *>( view.data ), static_cast<std::size_t>( ( view.bit_count + 7 ) / 8 ) };
            return f( bit_words<std::uint8_t>{ bytes, view.base, view.bit_count } );
        }
        case operand_view::shape_type::sorted_keys: {
            std::span<Key const> const keys{ static_cast<Key const *>( view.data ), view.count };
            return f( sorted_keys{ keys } );
        }
        case operand_view::shape_type::unsorted_keys:
            break;
    }
    std::span<Key const> const keys{ static_cast<Key const *>( view.data ), view.count };
    return f( keys );
}

} // namespace detail



} // namespace frsr::roaring
