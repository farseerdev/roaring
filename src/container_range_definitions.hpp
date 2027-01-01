#pragma once

// The bodies of the container functions that only the library's own code calls: the range operations (add, remove
// and flip of a closed range in one chunk's container) and the builders they use. containers.hpp declares them.

#include <frsr/roaring/containers.hpp>

#include <algorithm>
#include <cstring>
#include <new>
#include <numeric>

namespace frsr::roaring::detail {

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> bitset_handle_from_array_union(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    container_handle<Layout, CowPolicy> && reuse) {
    assert( !lhs.values.empty() && !rhs.values.empty() );
    auto result{ zeroed_bitset_block( std::move( reuse ) ) };
    auto bitset{ result.as_bitset() };
    auto & words{ bitset.words.as_array() };
    auto const set_bit{ [ &words ]( auto const value ) {
        words[ static_cast<std::size_t>( value ) >> 6U ] |= std::uint64_t{ 1 } << ( static_cast<unsigned>( value ) & 63U );
    } };
    for ( auto const value : lhs.values ) { set_bit( value ); }
    for ( auto const value : rhs.values ) { set_bit( value ); }
    // Counted over the words afterwards: a count kept while scattering costs more for every value than this pass.
    auto cardinality{ std::size_t{ 0 } };
    for ( auto const word : words ) { cardinality += static_cast<std::size_t>( std::popcount( word ) ); }
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    result.set_endpoints( std::min( lhs.values.front(), rhs.values.front() ), std::max( lhs.values.back(), rhs.values.back() ) );
    return result;
}

template <typename Layout, typename CowPolicy>
inline bool container_is_known_full(
    container_handle<Layout, CowPolicy> const & handle
) noexcept {
    if ( handle.stored_cardinality() != Layout::low_domain_size ) {
        return false;
    }
    if ( handle.holds_run() ) {
        auto const run{ handle.as_run() };
        return run.runs.size() == 1U &&
            run.runs.front().begin == 0U &&
            run.runs.front().end == std::numeric_limits<typename Layout::low_type>::max();
    }
    // Bitset (or a rare full-size array): cardinality alone is authoritative
    // when it equals the domain — matching CRoaring's bitset/array branches.
    return handle.holds_bitset() || handle.holds_array();
}

template <typename Layout>
inline void apply_range_to_words(
    word_array<Layout> & words,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    range_operation const op
) noexcept {
    if ( op == range_operation::add ) {
        set_range_in_words<Layout>( words, begin, end );
        return;
    }
    auto const first_word{ static_cast<std::size_t>( begin ) >> 6U };
    auto const last_word{ static_cast<std::size_t>( end ) >> 6U };
    auto const first_bit{ static_cast<unsigned>( begin ) & 63U };
    auto const last_bit{ static_cast<unsigned>( end ) & 63U };

    // the end words take a partial mask, the words between them are taken whole
    auto const first_mask{ std::numeric_limits<std::uint64_t>::max() << first_bit };
    auto const last_mask { std::numeric_limits<std::uint64_t>::max() >> ( 63U - last_bit ) };

    auto const apply{ [ op ]( std::uint64_t & word, std::uint64_t const mask ) noexcept {
        switch ( op ) {
            case range_operation::add:
                word |= mask;
                break;
            case range_operation::remove:
                word &= ~mask;
                break;
            case range_operation::flip:
                word ^= mask;
                break;
        }
    } };

    if ( first_word == last_word ) {
        apply( words[ first_word ], first_mask & last_mask );
        return;
    }
    apply( words[ first_word ], first_mask );
    for ( auto word_index{ first_word + 1U }; word_index < last_word; ++word_index ) {
        apply( words[ word_index ], std::numeric_limits<std::uint64_t>::max() );
    }
    apply( words[ last_word ], last_mask );
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> make_bitset_container_from_words( word_array<Layout> const & words ) {
    auto const cardinality{ std::ranges::fold_left(
        words,
        std::size_t{ 0 },
        []( std::size_t const acc, std::uint64_t const word ) noexcept {
            return acc + static_cast<std::size_t>( std::popcount( word ) );
        }
    ) };
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    auto result{ container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
    std::memcpy( result.payload_data_raw(), words.data(), sizeof( word_array<Layout> ) );
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    return result;
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> make_container_from_words(
    word_array<Layout> const & words,
    std::size_t const bitset_threshold
) {
    auto const cardinality{ std::ranges::fold_left(
        words,
        std::size_t{ 0 },
        []( std::size_t const acc, std::uint64_t const word ) noexcept {
            return acc + static_cast<std::size_t>( std::popcount( word ) );
        }
    ) };
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }

    auto const array_bytes{ cardinality * sizeof( typename Layout::low_type ) };
    auto const bitset_bytes{ Layout::word_count * sizeof( std::uint64_t ) };
    if ( cardinality >= bitset_threshold && bitset_bytes <= array_bytes ) {
        auto result{ container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
        std::memcpy( result.payload_data_raw(), words.data(), sizeof( word_array<Layout> ) );
        result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
        return result;
    }

    auto values{ values_from_words<Layout>( words ) };
    return make_container_from_sorted_values<Layout, CowPolicy, RunSelectionPolicy>( { values.data(), values.size() }, bitset_threshold );
}

template <typename Layout>
inline word_array<Layout> combine_words(
    word_array<Layout> lhs,
    word_array<Layout> const & rhs,
    set_operation const op
) noexcept {
    for ( std::size_t index{ 0 }; index < lhs.size(); ++index ) {
        switch ( op ) {
            case set_operation::bit_or:
                lhs[ index ] |= rhs[ index ];
                break;
            case set_operation::bit_and:
                lhs[ index ] &= rhs[ index ];
                break;
            case set_operation::bit_andnot:
                lhs[ index ] &= ~rhs[ index ];
                break;
            case set_operation::bit_xor:
                lhs[ index ] ^= rhs[ index ];
                break;
        }
    }
    return lhs;
}

template <typename Run>
inline std::size_t append_run_exclusive( Run * const runs, std::size_t n, std::size_t const begin, std::size_t const end ) noexcept {
    using low_type = decltype( Run::begin );
    if ( n == 0 || begin > static_cast<std::size_t>( runs[ n - 1 ].end ) + 1U ) {
        runs[ n ] = Run{ static_cast<low_type>( begin ), static_cast<low_type>( end ) };
        return n + 1U;
    }
    auto & last{ runs[ n - 1 ] };
    auto const old_end{ static_cast<std::size_t>( last.end ) };
    if ( old_end + 1U == begin ) {
        last.end = static_cast<low_type>( end );
        return n;
    }
    if ( begin == last.begin ) {  // wipes out the previous run
        if ( end < old_end ) {
            last = Run{ static_cast<low_type>( end + 1U ), static_cast<low_type>( old_end ) };
        } else if ( end > old_end ) {
            last = Run{ static_cast<low_type>( old_end + 1U ), static_cast<low_type>( end ) };
        } else {
            --n;
        }
        return n;
    }
    last.end = static_cast<low_type>( begin - 1U );
    if ( end < old_end ) {
        runs[ n ] = Run{ static_cast<low_type>( end + 1U ), static_cast<low_type>( old_end ) };
        return n + 1U;
    }
    if ( end > old_end ) {
        runs[ n ] = Run{ static_cast<low_type>( old_end + 1U ), static_cast<low_type>( end ) };
        return n + 1U;
    }
    return n;
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> flip_array_range(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    std::size_t const bitset_threshold
) {
    using handle_type = container_handle<Layout, CowPolicy>;
    using low_type    = typename Layout::low_type;
    using run_type    = ::frsr::roaring::run<low_type>;
    auto const view{ container.as_array().values };
    std::span<low_type const> const values{ view.data(), view.size() };
    auto const cardinality{ values.size() };
    auto const first{ std::lower_bound( values.begin(), values.end(), begin ) };
    auto const last { std::upper_bound( first         , values.end(), end   ) };
    auto const in_range{ static_cast<std::size_t>( last - first ) };
    auto const span    { static_cast<std::size_t>( end ) - begin + 1U };
    auto const new_cardinality{ cardinality - in_range + ( span - in_range ) };

    constexpr auto bitset_bytes{ Layout::word_count * sizeof( std::uint64_t ) };
    if ( span > cardinality && is_bitset_cardinality<Layout>( span - cardinality, bitset_threshold ) &&
         ( cardinality + 1U ) * sizeof( run_type ) + sizeof( low_type ) < bitset_bytes )
    {
        auto result{ handle_type::make_run() };
        auto ref{ result.as_run() };
        ref.runs.resize_uninitialized( static_cast<std::uint32_t>( cardinality + 1U ) );
        auto * const runs{ ref.runs.data() };
        std::size_t n{ 0 };
        auto in{ values.begin() };
        for ( ; in != first; ++in ) { n = append_run( runs, n, *in, *in ); }
        std::size_t next{ begin };  // first value of the range not yet decided
        for ( ; in != last; ++in ) {
            if ( *in > next ) { n = append_run( runs, n, next, std::size_t{ *in } - 1U ); }
            next = std::size_t{ *in } + 1U;
        }
        if ( next <= end ) { n = append_run( runs, n, next, end ); }
        for ( ; in != values.end(); ++in ) { n = append_run( runs, n, *in, *in ); }
        assert( n != 0 );
        ref.runs.resize_uninitialized( static_cast<std::uint32_t>( n ) );
        ref.sync_header();
        return result;
    }

    if ( is_bitset_cardinality<Layout>( new_cardinality, bitset_threshold ) ) {
        if ( begin == 0 && end == Layout::low_domain_size - 1U ) {
            // The negation of a whole array: all bits set, then the values cleared.
            auto result{ handle_type::make_bitset_uninitialized() };
            auto & words{ result.as_bitset().words.as_array() };
            words.fill( std::numeric_limits<std::uint64_t>::max() );
            for ( auto const value : values ) {
                words[ static_cast<std::size_t>( value ) >> 6U ] &= ~( std::uint64_t{ 1 } << ( value & 63U ) );
            }
            result.set_cardinality( static_cast<std::uint32_t>( new_cardinality ) );
            result.mark_endpoints_stale();
            return result;
        }
        auto result{ bitset_handle_from_sorted_values<Layout, CowPolicy>( values ) };
        apply_range_to_words<Layout>( result.as_bitset().words.as_array(), begin, end, range_operation::flip );
        result.set_cardinality( static_cast<std::uint32_t>( new_cardinality ) );
        result.mark_endpoints_stale();
        return result;
    }

    if ( new_cardinality == 0 ) { return handle_type{}; }
    auto result{ handle_type::make_array() };
    auto ref{ result.as_array() };
    ref.values.resize_uninitialized( static_cast<std::uint32_t>( new_cardinality ) );
    auto * out{ ref.values.data() };
    out = std::copy( values.begin(), first, out );
    auto in{ first };
    std::size_t value{ begin };
    for ( ; value <= end && in != last; ++value ) {
        if ( value != *in ) { *out++ = static_cast<low_type>( value ); } else { ++in; }
    }
    for ( ; value <= end; ++value ) { *out++ = static_cast<low_type>( value ); }
    std::copy( last, values.end(), out );
    ref.sync_header();
    return result;
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> make_container_from_runs(
    run_container<Layout> run,
    std::size_t const bitset_threshold
) {
    if ( run.size() == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }

    switch ( choose_run_container_kind<Layout>( run.size(), run.runs.size(), bitset_threshold ) ) {
        case container_kind::bitset: {
            word_array<Layout> words{};
            set_runs_in_words<Layout>( words, run.runs );
            return make_container_from_words<Layout, CowPolicy>( words, bitset_threshold );
        }
        case container_kind::run: return handle_from_run_container<Layout, CowPolicy>( run );
        case container_kind::array: break;
    }

    // Expand the runs into a sorted array handle.
    container_handle<Layout, CowPolicy> result;
    auto array{ result.as_array() };
    resize_uninitialized( array.values, run.size() );
    auto * out{ array.values.data() };
    run.for_each( [&]( typename Layout::low_type const value ) { *out++ = value; } );
    array.sync_header();
    return result;
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> flip_run_range(
    container_handle<Layout, CowPolicy> const & container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    std::size_t const bitset_threshold
) {
    using handle_type = container_handle<Layout, CowPolicy>;
    using low_type    = typename Layout::low_type;
    using run_type    = ::frsr::roaring::run<low_type>;
    auto const view{ container.as_run().runs };
    std::span<run_type const> const source{ view.data(), view.size() };
    auto result{ handle_type::make_run() };
    auto ref{ result.as_run() };
    // An exclusive-or with one interval adds at most one run.
    ref.runs.resize_uninitialized( static_cast<std::uint32_t>( source.size() + 1U ) );
    auto * const runs{ ref.runs.data() };
    std::size_t n{ 0 };
    auto in{ source.begin() };
    for ( ; in != source.end() && in->begin < begin; ++in ) { runs[ n++ ] = *in; }
    n = append_run_exclusive( runs, n, begin, end );
    for ( ; in != source.end(); ++in ) { n = append_run_exclusive( runs, n, in->begin, in->end ); }
    assert( n <= source.size() + 1U );
    if ( n == 0 ) { return handle_type{}; }
    ref.runs.resize_uninitialized( static_cast<std::uint32_t>( n ) );
    ref.sync_header();
    return settle_run_result<Layout, CowPolicy>( std::move( result ), bitset_threshold );
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> flip_bitset_range(
    container_handle<Layout, CowPolicy> && container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    std::size_t const bitset_threshold
) {
    auto & words{ container.as_bitset().words.as_array() };
    apply_range_to_words<Layout>( words, begin, end, range_operation::flip );
    auto const cardinality{ std::ranges::fold_left(
        words, std::size_t{ 0 }, []( std::size_t const acc, std::uint64_t const word ) noexcept { return acc + static_cast<std::size_t>( std::popcount( word ) ); }
    ) };
    if ( cardinality == 0 ) { return container_handle<Layout, CowPolicy>{}; }
    if ( !is_bitset_cardinality<Layout>( cardinality, bitset_threshold ) ) {
        failure_guard flip_back{ [ & ]() noexcept { apply_range_to_words<Layout>( words, begin, end, range_operation::flip ); } };
        auto const values{ values_from_words<Layout>( words ) };
        auto array{ container_handle<Layout, CowPolicy>::make_array_from_sorted( { values.data(), values.size() } ) };
        flip_back.dismiss();
        return array;
    }
    container.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    container.mark_endpoints_stale();
    return container;
}

// The change of form that an add or remove of a range makes on the side only saves space: when it cannot be allocated,
// the container, which has the range applied by then, stays in the form it has. `convert` moves from the container only
// when it returns it (see settle_run_result). optimize() and its variants call the conversions themselves and report.
template <typename Layout, typename CowPolicy, typename Convert>
[[nodiscard]] inline container_handle<Layout, CowPolicy> convert_if_memory_allows(
    container_handle<Layout, CowPolicy> && container, Convert const convert
) {
    try {
        return convert( std::move( container ) );
    } catch ( std::bad_alloc const & ) {
        return std::move( container );
    }
}

// Adds [ begin, end ] to a run container that holds values, or removes it, where the container lies, and settles its form.
// The runs are edited in place by the sole holder and on a copy for a shared one; a removal that touches no run leaves the
// container (shared or not) as it is, and one that takes every value leaves an empty container.
// [croaring-ref] deps/croaring/include/roaring/containers/containers.h:container_add_range, container_remove_range
template <typename Layout, typename CowPolicy>
inline void apply_range_to_runs(
    container_handle<Layout, CowPolicy> & container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    range_operation const op,
    std::size_t const bitset_threshold
) {
    assert( container.holds_run() && container.cardinality() != 0 && op != range_operation::flip );
    if ( op == range_operation::remove ) {
        if ( !container.payload_is_unshared() ) {
            // looked up first, so that a copy is made only for a range that has something to take
            using run_type = ::frsr::roaring::run<typename Layout::low_type>;
            auto const view{ std::as_const( container ).as_run().runs };
            std::span<run_type const> const runs{ view.data(), view.size() };
            auto const first{ std::ranges::lower_bound( runs, begin, {}, &run_type::end ) };
            if ( first == runs.end() || first->begin > end ) { return; }
        }
        if ( container.as_run().remove_closed_range( begin, end ) == 0 ) { return; }
        if ( container.cardinality() == 0 ) {
            container = container_handle<Layout, CowPolicy>{};
            return;
        }
    } else {
        container.as_run().add_closed_range( begin, end );
    }
    if ( !run_is_settled( container, bitset_threshold ) ) {
        container = convert_if_memory_allows( std::move( container ), [ bitset_threshold ]( container_handle<Layout, CowPolicy> && runs ) {
            return settle_run_result<Layout, CowPolicy>( std::move( runs ), bitset_threshold );
        } );
    }
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> apply_range_to_container(
    container_handle<Layout, CowPolicy> && container,
    typename Layout::low_type const begin,
    typename Layout::low_type const end,
    range_operation const op,
    std::size_t const bitset_threshold
) {
    using handle_type = container_handle<Layout, CowPolicy>;
    using low_type    = typename Layout::low_type;
    assert( op == range_operation::flip || !container.holds_run() || container.cardinality() == 0 );   // apply_range_to_runs() takes the others
    if ( op == range_operation::add && container.cardinality() == 0 ) {
        // A range is a run: an absent chunk takes it as one (the two values an array holds apart).
        // [croaring-ref] deps/croaring/include/roaring/containers/containers.h:container_add_range
        if ( static_cast<std::size_t>( end ) - begin < 2U ) {
            std::array<low_type, 2> const values{ begin, end };
            return handle_type::make_array_from_sorted( { values.data(), begin == end ? 1U : 2U } );
        }
        auto result{ handle_type::make_run() };
        auto ref{ result.as_run() };
        ref.runs.push_back( ::frsr::roaring::run<low_type>{ begin, end } );
        ref.sync_header();
        return result;
    }
    if ( op != range_operation::flip && container.holds_array() ) {
        // An array that stays below the bitset threshold is edited as an array: the values the range covers give way
        // to the whole range, or to nothing, and those above it move there. A larger result is built as words below.
        // [croaring-ref] deps/croaring/include/roaring/containers/containers.h:container_add_range, container_remove_range
        auto const view{ std::as_const( container ).as_array().values };
        auto const * const values{ view.data() };
        std::size_t const size  { view.size() };
        auto const * const first{ std::lower_bound( values, values + size, begin ) };
        auto const * const last { std::upper_bound( first , values + size, end   ) };
        auto const below { static_cast<std::size_t>( first - values ) };
        auto const above { static_cast<std::size_t>( values + size - last ) };
        auto const inside{ op == range_operation::add ? static_cast<std::size_t>( end ) - begin + 1U : 0U };
        auto const new_size{ below + inside + above };
        // The values are distinct and sorted, so an equal size means that the array held all of an added range, or none
        // of a removed one: it stays as it is, shared or not.
        if ( new_size == size ) { return container; }
        if ( new_size < bitset_threshold ) {
            if ( new_size == 0 ) { return handle_type{}; }
            auto array{ container.as_array() };   // makes the payload the container's own
            if ( new_size > size ) { array.values.resize_uninitialized( static_cast<std::uint32_t>( new_size ) ); }
            auto * const data{ array.values.data() };
            std::memmove( data + below + inside, data + size - above, above * sizeof( low_type ) );
            std::iota( data + below, data + below + inside, begin );
            if ( new_size < size ) { array.values.resize_uninitialized( static_cast<std::uint32_t>( new_size ) ); }
            array.sync_header();
            return convert_if_memory_allows( std::move( container ), [ bitset_threshold ]( handle_type && filled ) {
                return make_container_from_filled_array<Layout, CowPolicy, RunSelectionPolicy>( std::move( filled ), bitset_threshold );
            } );
        }
    }
    if ( op != range_operation::flip ) {
        FRSR_ROARING_INDETERMINATE auto words{ words_from_container<Layout>( container ) };
        apply_range_to_words<Layout>( words, begin, end, op );
        return make_container_from_words<Layout, CowPolicy, RunSelectionPolicy>( words, bitset_threshold );
    }
    if ( container.cardinality() == 0 ) {
        // container_range_of_ones: a run, but for the two values an array holds.
        if ( static_cast<std::size_t>( end ) - begin < 2U ) {
            std::array<low_type, 2> const values{ begin, end };
            return handle_type::make_array_from_sorted( { values.data(), begin == end ? 1U : 2U } );
        }
        auto result{ handle_type::make_run() };
        auto ref{ result.as_run() };
        ref.runs.push_back( ::frsr::roaring::run<low_type>{ begin, end } );
        ref.sync_header();
        return result;
    }
    switch ( container.kind() ) {
        case container_kind::array : return flip_array_range <Layout, CowPolicy>( container, begin, end, bitset_threshold );
        case container_kind::run   : return flip_run_range   <Layout, CowPolicy>( container, begin, end, bitset_threshold );
        case container_kind::bitset: return flip_bitset_range<Layout, CowPolicy>( std::move( container ), begin, end, bitset_threshold );
    }
    std::unreachable();
}

} // namespace frsr::roaring::detail
