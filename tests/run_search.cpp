// The two searches of a run list (one per lookup_order) against a plain scan: lists of every length up to 70 and some long ones, with
// random runs, runs of one value, runs that touch the ends of the value range and runs one value apart; probed with every value of the
// range or with each begin and end and their neighbours. Then every lookup of a bitmap, with each order and without one: contains() and
// contains_bulk() on containers of all kinds and on chunks that are not there, and the frozen view.
// And the search of ascending entries that both the arrays and the runs use, for each number of entries and each answer.
//
// Each list is an allocation of exactly its own size, so an address sanitizer build sees a read outside of it.

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using namespace frsr::roaring;
using run16 = run<std::uint16_t>;

enum class spacing : std::uint8_t { random, single_values, one_apart, touching_both_ends };
constexpr spacing all_spacings[]{ spacing::random, spacing::single_values, spacing::one_apart, spacing::touching_both_ends };

// `count` ascending runs with at least one value between neighbours.
[[nodiscard]] std::vector<run16> make_runs( std::size_t const count, spacing const s, std::mt19937_64 & rng ) {
    std::vector<run16> runs;
    if ( s == spacing::one_apart ) {
        auto next{ static_cast<std::uint32_t>( rng() % 100 ) };
        for ( std::size_t i{ 0 }; i < count; ++i ) {
            auto const last{ next + static_cast<std::uint32_t>( rng() % 16 ) };
            runs.push_back( { static_cast<std::uint16_t>( next ), static_cast<std::uint16_t>( last ) } );
            next = last + 2;
        }
        return runs;
    }
    // 2 * count distinct points are the begins and the ends in turn; moving those of run i up by i leaves a gap after each run
    auto const range{ 65536U - static_cast<std::uint32_t>( count ) };
    std::vector<bool> taken( range );
    std::vector<std::uint32_t> points;
    while ( points.size() < 2 * count ) {
        auto const p{ static_cast<std::uint32_t>( rng() % range ) };
        if ( !taken[ p ] ) { taken[ p ] = true; points.push_back( p ); }
    }
    std::ranges::sort( points );
    for ( std::size_t i{ 0 }; i < count; ++i ) {
        auto const begin{ static_cast<std::uint16_t>( points[ 2 * i ] + i ) };
        auto const end  { static_cast<std::uint16_t>( points[ 2 * i + 1 ] + i ) };
        runs.push_back( { begin, s == spacing::single_values ? begin : end } );
    }
    if ( s == spacing::touching_both_ends && count != 0 ) {
        runs.front().begin = 0;
        runs.back().end = 65535;
    }
    return runs;
}

[[nodiscard]] std::vector<std::uint16_t> edge_probes( std::vector<run16> const & runs ) {
    std::vector<std::uint16_t> probes{ 0, 1, 32767, 32768, 65534, 65535 };
    for ( auto const & r : runs ) {
        for ( int const near : { -1, 0, 1 } ) {
            probes.push_back( static_cast<std::uint16_t>( r.begin + near ) );
            probes.push_back( static_cast<std::uint16_t>( r.end + near ) );
        }
    }
    return probes;
}

[[nodiscard]] std::vector<std::size_t> list_lengths() {
    std::vector<std::size_t> lengths;
    for ( std::size_t n{ 0 }; n <= 70; ++n ) { lengths.push_back( n ); }
    for ( std::size_t const n : { 127UZ, 128UZ, 129UZ, 255UZ, 256UZ, 257UZ, 484UZ, 1000UZ, 2000UZ, 2047UZ } ) { lengths.push_back( n ); }
    return lengths;
}

constexpr lookup_order orders[]{ lookup_order::ascending, lookup_order::random };

[[nodiscard]] bool covered_by( std::vector<run16> const & runs, std::uint16_t const probe ) {
    return std::ranges::any_of( runs, [ probe ]( run16 const & r ) { return r.begin <= probe && probe <= r.end; } );
}

void expect_agreement( std::vector<run16> const & source, std::vector<std::uint16_t> const & probes ) {
    auto const exact{ std::make_unique_for_overwrite<run16[]>( source.size() ) };
    std::ranges::copy( source, exact.get() );
    for ( auto const probe : probes ) {
        auto const count  { static_cast<std::int32_t>( source.size() ) };
        auto const present{ covered_by( source, probe ) };
        ASSERT_EQ( detail::run_list_contains<lookup_order::ascending>( exact.get(), count, probe ), present ) << "count " << count << " probe " << probe;
        ASSERT_EQ( detail::run_list_contains<lookup_order::random   >( exact.get(), count, probe ), present ) << "count " << count << " probe " << probe;
    }
}

TEST( run_search, first_not_below_gives_each_answer ) {
    auto const check{ []<std::size_t stride>( std::integral_constant<std::size_t, stride> ) {
        for ( std::size_t count{ 1 }; count <= 300; ++count ) {
            // An entry is a block of `stride` values, and its last value decides: a look at an entry after the last one is outside.
            auto const size   { count * stride };
            auto const entries{ std::make_unique<std::uint16_t[]>( size ) };
            for ( std::size_t i{ 0 }; i < size; ++i ) { entries[ i ] = static_cast<std::uint16_t>( 2 * i + 1 ); }
            for ( std::size_t answer{ 0 }; answer <= count; ++answer ) {
                auto const bound{ answer == count ? 2 * size + 1 : 2 * ( ( answer + 1 ) * stride - 1 ) + 1 };
                auto const below{ [ = ]( std::uint16_t const * const entry ) noexcept { return entry[ stride - 1 ] < bound; } };
                auto const found{ detail::first_not_below<stride>( entries.get(), count, below ) };
                ASSERT_EQ( found - entries.get(), static_cast<std::ptrdiff_t>( answer * stride ) ) << count << " entries, stride " << stride;
            }
        }
    } };
    check( std::integral_constant<std::size_t, 1>{} );
    check( std::integral_constant<std::size_t, 16>{} );
}

TEST( run_search, agrees_with_a_scan_at_the_ends_of_every_run ) {
    std::mt19937_64 rng{ 0x5ea2c4 };
    for ( auto const s : all_spacings ) {
        for ( auto const count : list_lengths() ) {
            for ( int round{ 0 }; round < ( count <= 70 ? 8 : 1 ); ++round ) {
                auto const runs{ make_runs( count, s, rng ) };
                expect_agreement( runs, edge_probes( runs ) );
                if ( HasFatalFailure() ) { return; }
            }
        }
    }
}

TEST( run_search, agrees_with_a_scan_over_the_whole_range ) {
    std::mt19937_64 rng{ 0xf0117a };
    std::vector<std::uint16_t> whole_range( 65536 );
    std::iota( whole_range.begin(), whole_range.end(), std::uint16_t{ 0 } );
    for ( auto const s : all_spacings ) {
        for ( std::size_t const count : { 1UZ, 3UZ, 4UZ, 7UZ, 8UZ, 9UZ, 16UZ, 17UZ, 36UZ } ) {
            expect_agreement( make_runs( count, s, rng ), whole_range );
            if ( HasFatalFailure() ) { return; }
        }
    }
}

// One context for each form of contains_bulk, each carried from one probe to the next. A form that shared its context with
// another would find it moved to the right chunk already, and a missing check of the context would not show.
template <typename Bitmap>
struct bulk_contexts {
    typename Bitmap::bulk_context without_order;
    typename Bitmap::bulk_context by_order[ std::size( orders ) ];
};

// Every lookup of a bitmap must give `present`.
template <typename Bitmap>
void expect_lookups( Bitmap const & bitmap, bulk_contexts<Bitmap> & contexts, typename Bitmap::key_type const probe, bool const present ) {
    ASSERT_EQ( bitmap.contains( probe ), present ) << +probe;
    ASSERT_EQ( bitmap.contains_bulk( contexts.without_order, probe ), present ) << +probe;
    for ( std::size_t i{ 0 }; i < std::size( orders ); ++i ) {
        auto const order{ orders[ i ] };
        ASSERT_EQ( bitmap.contains( probe, order ), present ) << +probe << " order " << static_cast<int>( order );
        ASSERT_EQ( bitmap.contains_bulk( contexts.by_order[ i ], probe, order ), present ) << +probe << " order " << static_cast<int>( order );
        typename Bitmap::bulk_context fresh;
        ASSERT_EQ( bitmap.contains_bulk( fresh, probe, order ), present ) << +probe << " order " << static_cast<int>( order );
    }
}

template <typename Bitmap>
class lookup_orders : public testing::Test {};

template <typename Key, typename Cow>
using with = bitmap<Key, default_container_set<Key>, Cow>;
using bitmaps = testing::Types<
    with<std::uint16_t, cow_value_semantics>, with<std::uint16_t, cow_atomic_refcount>,
    with<std::uint32_t, cow_value_semantics>, with<std::uint32_t, cow_atomic_refcount>, with<std::uint32_t, cow_unsynchronized_refcount>,
    with<std::uint64_t, cow_value_semantics>, with<std::uint64_t, cow_atomic_refcount>, with<std::uint64_t, cow_unsynchronized_refcount>
>;
TYPED_TEST_SUITE( lookup_orders, bitmaps );

TYPED_TEST( lookup_orders, agree_on_a_run_container ) {
    using key = typename TypeParam::key_type;
    std::mt19937_64 rng{ 0xb17 };
    for ( std::size_t const count : { 1UZ, 2UZ, 3UZ, 4UZ, 5UZ, 7UZ, 8UZ, 9UZ, 15UZ, 16UZ, 17UZ, 33UZ, 36UZ, 100UZ, 484UZ, 1500UZ } ) {
        auto const runs{ make_runs( count, spacing::random, rng ) };
        key const base{ sizeof( key ) == 2 ? key{ 0 } : static_cast<key>( 5U << 16U ) };
        TypeParam bitmap;
        for ( auto const & r : runs ) { bitmap.add_closed_range( static_cast<key>( base | r.begin ), static_cast<key>( base | r.end ) ); }
        bitmap.optimize();
        ASSERT_EQ( bitmap.statistics().run_containers, bitmap.statistics().container_count() );
        std::vector<std::uint64_t> image( bitmap.frozen_size_bytes() / sizeof( std::uint64_t ) + 1 );
        bitmap.frozen_serialize( std::as_writable_bytes( std::span{ image } ) );
        auto const view{ TypeParam::frozen_view_from( std::as_bytes( std::span{ image } ) ) };
        bulk_contexts<TypeParam> contexts;
        for ( auto const low : edge_probes( runs ) ) {
            auto const probe{ static_cast<key>( base | low ) };
            expect_lookups( bitmap, contexts, probe, covered_by( runs, low ) );
            if ( this->HasFatalFailure() ) { return; }
            ASSERT_EQ( view.contains( probe ), covered_by( runs, low ) ) << +probe;
        }
    }
}

// Chunks of runs, arrays and bitsets with absent chunks between them, looked up in random order while the bitmap changes, so that the
// context meets a chunk it holds, another chunk, no chunk, and a chunk table that is no longer the one it was filled from.
TYPED_TEST( lookup_orders, agree_across_chunks_and_changes ) {
    using key = typename TypeParam::key_type;
    std::mt19937_64 rng{ 0xc4a96e };
    constexpr unsigned chunks{ sizeof( key ) == 2 ? 1 : 9 };
    TypeParam bitmap;
    std::set<key> reference;
    for ( unsigned c{ 0 }; c < chunks; c += 2 ) {
        auto const base{ static_cast<std::uint64_t>( c ) << 16U };
        for ( std::uint32_t low{ 0 }; low < 65536; low += ( c / 2 ) % 3 == 1 ? 97 : 200 ) {
            // chunk 0, 6: runs; 2, 8: arrays of single values; 4: a bitset
            auto const kind{ ( c / 2 ) % 3 };
            for ( std::uint32_t i{ 0 }; i < ( kind == 0 ? 60U : kind == 1 ? 1U : 100U ) && low + i < 65536; i += kind == 2 ? 2 : 1 ) {
                reference.insert( static_cast<key>( base | ( low + i ) ) );
            }
        }
    }
    for ( auto const value : reference ) { static_cast<void>( bitmap.add( value ) ); }
    bitmap.optimize();
    if ( chunks > 1 ) {
        ASSERT_NE( bitmap.statistics().run_containers, 0U );
        ASSERT_NE( bitmap.statistics().array_containers, 0U );
        ASSERT_NE( bitmap.statistics().bitset_containers, 0U );
    }
    bulk_contexts<TypeParam> contexts;
    std::uint64_t chunk{ 0 };
    for ( int i{ 0 }; i < 20000; ++i ) {
        if ( rng() % 8 == 0 ) { chunk = rng() % chunks; }
        auto const probe{ static_cast<key>( chunk << 16U | ( rng() & 0xFFFFU ) ) };
        expect_lookups( bitmap, contexts, probe, reference.contains( probe ) );
        if ( this->HasFatalFailure() ) { return; }
        if ( i % 500 == 499 ) {
            auto const changed{ static_cast<key>( ( rng() % chunks ) << 16U | ( rng() & 0xFFFFU ) ) };
            if ( reference.erase( changed ) != 0 ) { static_cast<void>( bitmap.remove( changed ) ); }
            else { reference.insert( changed ); static_cast<void>( bitmap.add( changed ) ); }
        }
    }
}

TEST( run_search, the_default_order_follows_the_switch ) {
    static_assert( default_lookup_order == ( FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP != 0 ? lookup_order::random : lookup_order::ascending ) );
    static_assert( ( ( detail::machinery_switches::signature >> 15U ) & 1U ) == ( FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP != 0 ? 1U : 0U ) );
}

} // namespace
