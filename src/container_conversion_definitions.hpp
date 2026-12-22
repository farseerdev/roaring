#pragma once

// The bodies of the functions that build a container from sorted values or words, or decide which kind it is:
// only the library's own code calls them (the bitmap's container makers, defined in bitmap_definitions.hpp).
// containers.hpp declares them.

#include <frsr/roaring/containers.hpp>

namespace frsr::roaring::detail {

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> run_handle_from_counted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const run_count
) {
    using low_type = typename Layout::low_type;
    assert( !sorted_values.empty() );
    auto result{ container_handle<Layout, CowPolicy>::make_run() };
    auto ref{ result.as_run() };
    ref.runs.resize_uninitialized( static_cast<std::uint32_t>( run_count ) );
    auto * const runs{ ref.runs.data() };
    [[ maybe_unused ]] bool written{ false };
#if FRSR_ROARING_X86_V4 && FRSR_ROARING_ENABLE_RUNS_FROM_SORTED
    if constexpr ( std::same_as<low_type, std::uint16_t> ) {
        if ( have_x86_v4() ) [[ likely ]] {
            x86_v4::runs_from_sorted_uint16( sorted_values.data(), sorted_values.size(), runs );
            written = true;
        }
    }
#endif
    if ( !written ) {
        // Walked by index: on AArch64 this takes little more than half the time of the same loop over the span's
        // iterators.
        auto n{ std::size_t{ 0 } };
        auto begin{ sorted_values.front() };
        auto previous{ begin };
        auto const * const values{ sorted_values.data() };
        for ( std::size_t i{ 1 }; i < sorted_values.size(); ++i ) {
            auto const value{ values[ i ] };
            // Distinct sorted values: `previous + 1` wraps only past the last value of the domain, which nothing follows.
            if ( value != static_cast<low_type>( previous + 1U ) ) {
                runs[ n ] = { begin, previous };
                ++n;
                begin = value;
            }
            previous = value;
        }
        runs[ n ] = { begin, previous };
        ++n;
        assert( n == run_count );
    }
    result.set_cardinality( static_cast<std::uint32_t>( sorted_values.size() ) );
    result.set_endpoints( sorted_values.front(), sorted_values.back() );
    return result;
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> run_handle_from_counted_words(
    std::span<std::uint64_t const> const words,
    std::size_t const run_count,
    std::size_t const cardinality
) {
    using low_type = typename Layout::low_type;
    constexpr auto all_ones{ ~std::uint64_t{ 0 } };
    assert( run_count != 0 );
    auto result{ container_handle<Layout, CowPolicy>::make_run() };
    auto ref{ result.as_run() };
    ref.runs.resize_uninitialized( static_cast<std::uint32_t>( run_count ) );
    auto * const runs{ ref.runs.data() };
    // The word position is a 32-bit count: on AArch64 the loops that step over empty and full words are faster so
    // than with a 64-bit position.
    auto const last_word{ static_cast<std::uint32_t>( words.size() - 1U ) };
    auto const * const data{ words.data() };
    auto n{ std::size_t{ 0 } };
    std::uint32_t word_index{ 0 };
    auto word{ data[ 0 ] };
    for ( ;; ) {
        while ( word == 0 && word_index < last_word ) {
            word = data[ ++word_index ];
        }
        if ( word == 0 ) {
            break;
        }
        auto const begin{ word_index * 64U + static_cast<std::uint32_t>( std::countr_zero( word ) ) };
        // The bits below the run's start set too, so the run ends at the first clear bit of what follows.
        auto filled{ word | ( word - 1U ) };
        while ( filled == all_ones && word_index < last_word ) {
            filled = data[ ++word_index ];
        }
        if ( filled == all_ones ) {
            runs[ n ] = { static_cast<low_type>( begin ), std::numeric_limits<low_type>::max() };
            ++n;
            break;
        }
        auto const end{ word_index * 64U + static_cast<std::uint32_t>( std::countr_zero( ~filled ) ) };
        runs[ n ] = { static_cast<low_type>( begin ), static_cast<low_type>( end - 1U ) };
        ++n;
        word = filled & ( filled + 1U );
    }
    assert( n == run_count );
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    result.set_endpoints( runs[ 0 ].begin, runs[ n - 1U ].end );
    return result;
}

template <typename Layout>
inline std::optional<run_container<Layout>> try_make_run_from_sorted_values_capped(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const byte_limit
) {
    if ( sorted_values.empty() ) {
        return run_container<Layout>{};
    }

    run_container<Layout> result;
    auto current_begin{ sorted_values.front() };
    auto current_end{ current_begin };
    auto const push_run = [&]( typename Layout::low_type const begin, typename Layout::low_type const end ) -> bool {
        result.runs.push_back( run<typename Layout::low_type>{ begin, end } );
        if ( result.runs.size() * sizeof( typename run_container<Layout>::run ) >= byte_limit ) {
            return false;
        }
        result.cardinality += static_cast<std::size_t>( end ) - static_cast<std::size_t>( begin ) + 1U;
        return true;
    };

    for ( auto index{ std::size_t{ 1 } }; index < sorted_values.size(); ++index ) {
        auto const value{ sorted_values[ index ] };
        if (
            value == current_end ||
            ( current_end != std::numeric_limits<typename Layout::low_type>::max() &&
              value == static_cast<typename Layout::low_type>( current_end + 1U ) )
        ) {
            current_end = value;
            continue;
        }
        if ( !push_run( current_begin, current_end ) ) {
            return std::nullopt;
        }
        current_begin = value;
        current_end = value;
    }
    if ( !push_run( current_begin, current_end ) ) {
        return std::nullopt;
    }
    return result;
}

template <typename Layout>
inline std::size_t run_count_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const cap) noexcept {
    using low_type = typename Layout::low_type;
    if ( sorted_values.empty() ) {
        return 0;
    }

    // A run starts at every value that is not its predecessor plus one (the predecessor plus one wraps to zero
    // past the domain's last value, which no greater value can equal). Counted a block at a time with no branch
    // inside a block, which the compiler turns into vector compares; the cap is checked between blocks. A value
    // adds at most one run, so a block no longer than the runs still missing to the cap cannot overshoot it: the
    // count stops at the same value a value-at-a-time scan would.
    constexpr std::size_t max_block{ 256 };
    auto const * const values{ sorted_values.data() };
    auto const size{ sorted_values.size() };
    auto run_count{ std::size_t{ 1 } };
    for ( auto index{ std::size_t{ 1 } }; index < size && run_count < cap; ) {
        auto const block{ std::min( cap - run_count, max_block ) };
        auto const block_end{ std::min( index + block, size ) };
        // A block's count fits sixteen bits (max_block), and is kept that narrow: the compiler then counts in lanes
        // as wide as the values, sixteen to a 256-bit register, where a count as wide as size_t gets four.
        static_assert( max_block <= std::numeric_limits<std::uint16_t>::max() );
        std::uint16_t starts{ 0 };
        for ( ; index < block_end; ++index ) {
            starts = static_cast<std::uint16_t>( starts + ( values[ index ] != static_cast<low_type>( values[ index - 1U ] + 1U ) ) );
        }
        run_count += starts;
    }
    return std::min( run_count, cap );
}

template <typename Layout>
inline std::size_t run_count_from_bitset_words(
    std::span<std::uint64_t const> const words,
    std::size_t const cap) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return run_count_from_words_v4( words.data(), words.size(), cap );
    }
#endif
    // A block of words a step, the top bit of the word before read from the words themselves, so no word waits for the
    // one before it; the sum is compared against `cap` once a block.
    auto const n{ words.size() };
    if ( n == 0 ) {
        return 0;
    }
    auto const starts_of{ [ &words ]( std::size_t const i ) noexcept {
        return static_cast<std::size_t>( std::popcount( words[ i ] & ~( ( words[ i ] << 1U ) | ( words[ i - 1 ] >> 63U ) ) ) );
    } };
    auto run_count{ static_cast<std::size_t>( std::popcount( words[ 0 ] & ~( words[ 0 ] << 1U ) ) ) };
    std::size_t i{ 1 };
#if defined( __aarch64__ ) || defined( _M_ARM64 )
    // The counted loop over sixty-four words, summed in 32 bits, is the form the compiler turns into vector code on AArch64;
    // eight words a step were counted a word at a time through the scalar registers there, which took a fifth longer than
    // the reference's loop. (The words after the first, in blocks of 64 and then of 8: a bitset of 1024 words has 1023.)
    auto const count_blocks{ [ & ]< std::size_t BlockWords >() noexcept {
        for ( ; i + BlockWords <= n && run_count < cap; i += BlockWords ) {
            std::uint32_t sum{ 0 };
            for ( std::size_t j{ 0 }; j < BlockWords; ++j ) {
                sum += static_cast<std::uint32_t>( starts_of( i + j ) );
            }
            run_count += sum;
        }
    } };
    count_blocks.template operator()<64>();
    count_blocks.template operator()<8>();
#else
    // Eight words a step compile to vector code here; sixty-four took a twentieth longer (clang and g++, AVX2).
    for ( ; i + 8 <= n && run_count < cap; i += 8 ) {
        std::size_t sum{ 0 };
        for ( std::size_t j{ 0 }; j < 8; ++j ) {
            sum += starts_of( i + j );
        }
        run_count += sum;
    }
#endif
    for ( ; i < n && run_count < cap; ++i ) {
        run_count += starts_of( i );
    }
    return std::min( run_count, cap );
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> bitset_handle_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    container_handle<Layout, CowPolicy> && reuse) {
    // A retired scratch bitset (chunk_store::take_retired) is rezeroed in place
    // instead of allocating a fresh 8 KB block (scratch-reuse path).
    auto result{ [&]() {
        if ( reuse.holds_bitset() ) {
            std::memset( reuse.payload_data_raw(), 0, Layout::word_count * sizeof( std::uint64_t ) );
            return std::move( reuse );
        }
        return container_handle<Layout, CowPolicy>::make_bitset_zeroed();
    }() };
    auto bitset{ result.as_bitset() };
    auto & words{ bitset.words.as_array() };
    for ( auto const value : sorted_values ) {
        auto const word_index{ static_cast<std::size_t>( value ) >> 6U };
        auto const bit_index{ static_cast<unsigned>( value ) & 63U };
        words[ word_index ] |= std::uint64_t{ 1 } << bit_index;
    }
    result.set_cardinality( static_cast<std::uint32_t>( sorted_values.size() ) );
    if ( !sorted_values.empty() ) {
        result.set_endpoints( sorted_values.front(), sorted_values.back() );
    }
    return result;
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> run_handle_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values
) {
    auto result{ container_handle<Layout, CowPolicy>::make_run() };
    result.as_run().from_sorted_values( sorted_values );
    return result;
}

template <typename Layout, typename RunSelectionPolicy, typename CountRuns>
inline container_kind choose_container_kind(
    std::size_t const cardinality,
    std::size_t const bitset_threshold,
    CountRuns && count_runs
) {
    auto const can_consider_run{ RunSelectionPolicy::eager && cardinality >= 64U };
    auto const array_bytes{ cardinality * sizeof( typename Layout::low_type ) };
    auto const bitset_bytes{ Layout::word_count * sizeof( std::uint64_t ) };
    // Only the ORDER of run_bytes against array_bytes/bitset_bytes matters below, so
    // the run scan may stop at the first count that can no longer win — decision-
    // equivalent, because a capped (hence >= the cap's bound) run_bytes fails both
    // the `run_bytes < array_bytes` and the `bitset_bytes <= run_bytes` tests
    // exactly as the true count would.
    constexpr auto run_bytes_per_run{ sizeof( typename run_container<Layout>::run ) };
    auto const run_count_cap{ std::max( array_bytes, bitset_bytes ) / run_bytes_per_run + 1U };
    auto const run_bytes{
        can_consider_run
            ? count_runs( run_count_cap ) * run_bytes_per_run
            : std::numeric_limits<std::size_t>::max()
    };

    if ( cardinality >= bitset_threshold && bitset_bytes <= run_bytes ) {
        return container_kind::bitset;
    }
    if ( can_consider_run && run_bytes < array_bytes ) {
        return container_kind::run;
    }
    return container_kind::array;
}

template <typename Layout, typename RunSelectionPolicy>
inline container_kind choose_sorted_container_kind(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const bitset_threshold
) {
    return choose_container_kind<Layout, RunSelectionPolicy>(
        sorted_values.size(),
        bitset_threshold,
        [ sorted_values ]( std::size_t const cap ) { return run_count_from_sorted_values<Layout>( sorted_values, cap ); }
    );
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> make_container_from_sorted_values(
    std::span<typename Layout::low_type const> const sorted_values,
    std::size_t const bitset_threshold
) {
    if ( sorted_values.empty() ) {
        return container_handle<Layout, CowPolicy>{};
    }
    switch ( choose_sorted_container_kind<Layout, RunSelectionPolicy>( sorted_values, bitset_threshold ) ) {
        case container_kind::bitset: return bitset_handle_from_sorted_values<Layout, CowPolicy>( sorted_values );
        case container_kind::run   : return run_handle_from_sorted_values   <Layout, CowPolicy>( sorted_values );
        case container_kind::array : break;
    }
    return container_handle<Layout, CowPolicy>::make_array_from_sorted( sorted_values );
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> make_container_from_sorted_vector(
    small_array_values<typename Layout::low_type> && sorted_values,
    std::size_t const bitset_threshold
) {
    return make_container_from_sorted_values<Layout, CowPolicy, RunSelectionPolicy>( { sorted_values.data(), sorted_values.size() }, bitset_threshold );
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> optimize_container_for_storage(
    container_handle<Layout, CowPolicy> && container,
    std::size_t const bitset_threshold
) {
    using handle_type = container_handle<Layout, CowPolicy>;
    using low_type    = typename Layout::low_type;
    constexpr auto bitset_bytes{ Layout::word_count * sizeof( std::uint64_t ) };
    if ( container.holds_run() ) {
        if ( container.cardinality() == 0 ) {
            return handle_type{};
        }
        if constexpr ( RunSelectionPolicy::eager ) {
            // [croaring-ref] deps/croaring/src/containers/convert.c:convert_run_to_efficient_container
            return settle_run_result<Layout, CowPolicy>( std::move( container ), bitset_threshold );
        } else {
            if ( container.cardinality() >= bitset_threshold ) {
                return bitset_handle_from_runs<Layout, CowPolicy>( std::as_const( container ).as_run().runs );
            }
            return array_handle_from_container<Layout, CowPolicy>( container );
        }
    }
    if ( container.holds_array() ) {
        auto const view{ std::as_const( container ).as_array().values };
        std::span<low_type const> const values{ view.data(), view.size() };
        if ( values.empty() ) {
            return handle_type{};
        }
        auto const array_bytes   { values.size() * sizeof( low_type ) };
        auto const bitset_allowed{ values.size() >= bitset_threshold };
        auto const cap           { run_count_cap<Layout>( bitset_allowed ? std::max( array_bytes, bitset_bytes ) : array_bytes ) };
        auto const run_count     { RunSelectionPolicy::eager ? run_count_from_sorted_values<Layout>( values, cap ) : cap };
        auto const run_bytes     { run_serialized_bytes<Layout>( run_count ) };
        if ( bitset_allowed && bitset_bytes <= run_bytes ) {
            return bitset_handle_from_sorted_values<Layout, CowPolicy>( values );
        }
        if ( run_bytes < array_bytes ) {
            return run_handle_from_counted_values<Layout, CowPolicy>( values, run_count );
        }
        return container;
    }
    auto const cardinality{ static_cast<std::size_t>( container.cardinality() ) };
    if ( cardinality == 0 ) {
        return handle_type{};
    }
    auto const bitset{ std::as_const( container ).as_bitset() };
    std::span<std::uint64_t const> const words{ bitset.words.as_array() };
    auto const array_bytes    { cardinality * sizeof( low_type ) };
    auto const holds_as_bitset{ cardinality >= bitset_threshold && bitset_bytes <= array_bytes };
    // Runs are compared with the bitset when it may stay one, and only with the array otherwise.
    auto const cap            { run_count_cap<Layout>( holds_as_bitset ? bitset_bytes : array_bytes ) };
    auto const run_count      { RunSelectionPolicy::eager ? run_count_from_bitset_words<Layout>( words, cap ) : cap };
    auto const run_bytes      { run_serialized_bytes<Layout>( run_count ) };
    if ( holds_as_bitset && bitset_bytes <= run_bytes ) {
        return container;
    }
    if ( run_bytes < array_bytes ) {
        return run_handle_from_counted_words<Layout, CowPolicy>( words, run_count, cardinality );
    }
    return array_from_bitset<Layout, CowPolicy>( bitset, static_cast<std::uint32_t>( cardinality ) );
}

template <typename Layout, typename CowPolicy>
inline container_handle<Layout, CowPolicy> optimize_bitset_run_only( container_handle<Layout, CowPolicy> && container ) {
    constexpr auto bitset_bytes{ Layout::word_count * sizeof( std::uint64_t ) };
    auto const cardinality{ static_cast<std::size_t>( container.cardinality() ) };
    std::span<std::uint64_t const> const words{ std::as_const( container ).as_bitset().words.as_array() };
    auto const array_bytes{ cardinality * sizeof( typename Layout::low_type ) };
    auto const kept_bytes { std::min( bitset_bytes, array_bytes ) };
    auto const run_count  { run_count_from_bitset_words<Layout>( words, run_count_cap<Layout>( kept_bytes ) ) };
    auto const run_bytes  { run_serialized_bytes<Layout>( run_count ) };
    if ( kept_bytes <= run_bytes ) {
        return container;
    }
    return run_handle_from_counted_words<Layout, CowPolicy>( words, run_count, cardinality );
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> optimize_container_keep_bitsets(
    container_handle<Layout, CowPolicy> && container,
    std::size_t const bitset_threshold
) {
    if ( container.holds_bitset() ) {
        return container;
    }
    return optimize_container_for_storage<Layout, CowPolicy, RunSelectionPolicy>( std::move( container ), bitset_threshold );
}

template <typename Layout, typename CowPolicy, typename RunSelectionPolicy>
inline container_handle<Layout, CowPolicy> make_container_from_sorted_keys(
    std::span<typename Layout::key_type const> const sorted_keys,
    std::size_t const bitset_threshold
) {
    using handle_type = container_handle<Layout, CowPolicy>;
    assert( !sorted_keys.empty() );
    auto const * const keys{ sorted_keys.data() };
    auto const size { sorted_keys.size() };
    auto const front{ Layout::low_key( sorted_keys.front() ) };
    auto const back { Layout::low_key( sorted_keys.back () ) };
    // Ascending, so a duplicate equals the value before it and a run starts past a gap: both counted on the side,
    // which keeps the copy and the counts free of a dependency from one value to the next.
    if ( size >= bitset_threshold ) {
        // Decided before anything is built, from the distinct values and their runs; a bitset is scattered straight
        // from the keys, any other form is settled from the array below.
        auto repeats  { std::uint32_t{ 0 } };
        auto run_count{ std::size_t{ 1 } };
        for ( std::size_t i{ 1 }; i < size; ++i ) {
            auto const step{ keys[ i ] - keys[ i - 1U ] };
            repeats   += static_cast<std::uint32_t>( step == 0U );
            run_count += static_cast<std::size_t>( step > 1U );
        }
        auto const distinct{ static_cast<std::uint32_t>( size ) - repeats };
        auto const kind{ choose_container_kind<Layout, RunSelectionPolicy>(
            distinct,
            bitset_threshold,
            [ run_count ]( std::size_t const cap ) { return std::min( run_count, cap ); }
        ) };
        if ( kind == container_kind::bitset ) {
            auto result{ handle_type::make_bitset_zeroed() };
            auto & words{ result.as_bitset().words.as_array() };
            for ( std::size_t i{ 0 }; i < size; ++i ) {
                auto const low{ Layout::low_key( keys[ i ] ) };
                words[ static_cast<std::size_t>( low ) >> 6U ] |= std::uint64_t{ 1 } << ( static_cast<unsigned>( low ) & 63U );
            }
            result.set_cardinality( distinct );
            result.set_endpoints( front, back );
            return result;
        }
    }
    auto repeats{ std::uint32_t{ 0 } };
    handle_type result;
    auto array{ result.as_array() };
    array.values.resize_uninitialized( static_cast<std::uint32_t>( size ) );
    auto * const out{ array.values.data() };
    out[ 0 ] = front;
    for ( std::size_t i{ 1 }; i < size; ++i ) {
        out[ i ]  = Layout::low_key( keys[ i ] );
        repeats  += static_cast<std::uint32_t>( keys[ i ] == keys[ i - 1U ] );
    }
    if ( repeats != 0 ) [[unlikely]] {
        array.values.resize_uninitialized( static_cast<std::uint32_t>( std::unique( out, out + size ) - out ) );
    }
    array.sync_header();
    return make_container_from_filled_array<Layout, CowPolicy, RunSelectionPolicy>( std::move( result ), bitset_threshold );
}

} // namespace frsr::roaring::detail
