// contains() / contains_bulk() answer correctly in every state a bitmap can reach:
// built sorted or out of order, grown by add_many in reverse batches, shrunk by
// remove (including emptying whole chunks), run-optimized, copied and moved - over
// array, bitset, run and mixed containers, with few chunks and with many (more than
// the chunk-lookup index threshold), at chunk strides from adjacent to 2^40 apart.
//
// The oracle is a sorted std::vector; probes are members, neighbours of members,
// values in absent chunks, and the key-domain edges.

#include "bitmap_definitions.hpp"
#include "kernel_test_support.hpp"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <utility>

namespace {

using namespace frsr::roaring;
using namespace frsr::roaring::kernel_test;

using CowBitmap32 = bitmap<std::uint32_t, default_container_set<std::uint32_t>, cow_atomic_refcount>;
using LazyCowBitmap32 = bitmap<
    std::uint32_t, default_container_set<std::uint32_t>, cow_atomic_refcount, run_selection_lazy
>;

enum class kinds : std::uint8_t { arrays, bitsets, runs, mixed };

[[nodiscard]] constexpr char const * name_of( kinds const k ) noexcept {
    switch ( k ) {
        case kinds::arrays:  return "arrays";
        case kinds::bitsets: return "bitsets";
        case kinds::runs:    return "runs";
        case kinds::mixed:   return "mixed";
    }
    return "?";
}

// The low 16 bits of one chunk, in the container kind asked for (before any
// optimize(): an array is built below the array limit, a bitset above it, a run as
// one long run).
[[nodiscard]] std::vector<std::uint16_t> chunk_lows( kinds const k, std::size_t const index, std::mt19937_64 & rng ) {
    auto const which{ k == kinds::mixed ? static_cast<kinds>( index % 3 ) : k };
    switch ( which ) {
        case kinds::arrays:  return make_pattern( pattern::random, 50 + rng() % 1500, rng );
        case kinds::bitsets: return make_pattern( pattern::random, 5000 + rng() % 20000, rng );
        default: { // runs: a few long ones
            std::vector<std::uint16_t> lows;
            for ( std::uint32_t r{ 0 }; r < 3; ++r ) {
                auto const first{ r * 20000U + static_cast<std::uint32_t>( rng() % 500 ) };
                auto const length{ 300U + static_cast<std::uint32_t>( rng() % 3000 ) };
                for ( std::uint32_t i{ 0 }; i < length; ++i ) { lows.push_back( static_cast<std::uint16_t>( first + i ) ); }
            }
            return lows;
        }
    }
}

template <typename Key>
[[nodiscard]] std::vector<Key> make_values( kinds const k, std::size_t const chunks, Key const stride, std::mt19937_64 & rng ) {
    std::vector<Key> values;
    for ( std::size_t c{ 0 }; c < chunks; ++c ) {
        auto const base{ static_cast<Key>( ( static_cast<Key>( c ) + 1 ) * stride ) };
        for ( auto const low : chunk_lows( k, c, rng ) ) { values.push_back( static_cast<Key>( base + low ) ); }
    }
    return sorted_unique( std::move( values ) );
}

template <typename Key>
struct probes {
    std::vector<Key> hits, misses;
};

// Members (every one when few, a stride otherwise), neighbours that are not members,
// values in chunks nobody holds, and the domain edges.
template <typename Key>
[[nodiscard]] probes<Key> make_probes( std::vector<Key> const & values, Key const stride, std::mt19937_64 & rng ) {
    probes<Key> p;
    auto const step{ std::max<std::size_t>( 1, values.size() / 20000 ) };
    for ( std::size_t i{ 0 }; i < values.size(); i += step ) { p.hits.push_back( values[ i ] ); }
    auto const consider{ [&]( Key const v ) {
        if ( !std::ranges::binary_search( values, v ) ) { p.misses.push_back( v ); }
    } };
    for ( std::size_t i{ 0 }; i < values.size(); i += step ) {
        consider( static_cast<Key>( values[ i ] + 1 ) );
        consider( static_cast<Key>( values[ i ] - 1 ) );
        consider( static_cast<Key>( values[ i ] ^ 0x8000 ) );
    }
    for ( std::size_t i{ 0 }; i < 4000; ++i ) {
        // A chunk key nobody holds: between the held ones, below, or above.
        auto const chunk{ static_cast<Key>( rng() % ( values.size() / 20 + 3 ) ) };
        consider( static_cast<Key>( chunk * stride + ( stride > 65536 ? stride / 2 : 0 ) + ( rng() & 0xFFFF ) ) );
    }
    consider( 0 );
    consider( static_cast<Key>( ~Key{ 0 } ) );
    consider( static_cast<Key>( ~Key{ 0 } - 65535 ) );
    return p;
}

// Every probe order through one context of the given type.
template <typename Context, typename Bitmap>
void expect_bulk_contains_everything( Bitmap const & bm, probes<typename Bitmap::key_type> const & p, std::mt19937_64 & rng ) {
    auto const bulk{ [&]( auto const & probes_in_order, bool const expected, char const * const what ) {
        Context ctx{};
        std::size_t bad{ 0 };
        for ( auto const v : probes_in_order ) { bad += bm.contains_bulk( ctx, v ) == expected ? 0 : 1; }
        EXPECT_EQ( bad, 0U ) << what;
    } };
    auto hits{ p.hits };
    auto misses{ p.misses };
    std::ranges::sort( misses );
    // Ascending, hits and misses mixed: how a walk over sorted keys asks.
    std::vector<typename Bitmap::key_type> all( hits );
    all.insert( all.end(), misses.begin(), misses.end() );
    std::ranges::sort( all );
    Context walk{};
    std::size_t wrong{ 0 };
    for ( auto const v : all ) { wrong += bm.contains_bulk( walk, v ) == std::ranges::binary_search( p.hits, v ) ? 0 : 1; }
    EXPECT_EQ( wrong, 0U ) << "contains_bulk ascending, mixed";
    bulk( hits, true, "contains_bulk ascending hits" );
    bulk( misses, false, "contains_bulk ascending misses" );
    std::ranges::shuffle( hits, rng );
    std::ranges::shuffle( misses, rng );
    bulk( hits, true, "contains_bulk permuted hits" );
    bulk( misses, false, "contains_bulk permuted misses" );
    // Interleaved hits and misses through one context.
    Context ctx{};
    std::size_t bad{ 0 };
    for ( std::size_t i{ 0 }; i < std::min( hits.size(), misses.size() ); ++i ) {
        bad += bm.contains_bulk( ctx, hits[ i ] ) ? 0 : 1;
        bad += bm.contains_bulk( ctx, misses[ i ] ) ? 1 : 0;
    }
    EXPECT_EQ( bad, 0U ) << "contains_bulk interleaved";
}

template <typename Bitmap>
void expect_contains_everything( Bitmap const & bm, probes<typename Bitmap::key_type> const & p, std::mt19937_64 & rng ) {
    std::size_t wrong{ 0 };
    for ( auto const v : p.hits ) { wrong += bm.contains( v ) ? 0 : 1; }
    EXPECT_EQ( wrong, 0U ) << "contains() missed members";
    wrong = 0;
    for ( auto const v : p.misses ) { wrong += bm.contains( v ) ? 1 : 0; }
    EXPECT_EQ( wrong, 0U ) << "contains() reported non-members";

    // The bulk form, ascending (the cached-chunk lane) and in a permuted order.
    expect_bulk_contains_everything<typename Bitmap::bulk_context      >( bm, p, rng );
    expect_bulk_contains_everything<typename Bitmap::const_bulk_context>( bm, p, rng );
}

template <typename Bitmap>
void contains_in_all_states_case( kinds const k, std::size_t const chunks, typename Bitmap::key_type const stride ) {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0xC0DE + chunks };
    auto const values{ make_values<key_type>( k, chunks, stride, rng ) };
    auto const p{ make_probes<key_type>( values, stride, rng ) };
    SCOPED_TRACE( ::testing::Message() << name_of( k ) << ", " << chunks << " chunks, stride " << static_cast<unsigned long long>( stride ) << ", " << values.size() << " values" );

    // Extra values in the same chunks and in chunks of their own, to be removed again.
    auto const extra{ [&] {
        std::vector<key_type> v;
        for ( std::size_t i{ 0 }; i < values.size() / 8; ++i ) { v.push_back( static_cast<key_type>( values[ rng() % values.size() ] ^ 0x4001 ) ); }
        for ( std::size_t c{ 0 }; c < 40; ++c ) { v.push_back( static_cast<key_type>( ( static_cast<key_type>( chunks + 2 + c ) ) * stride + ( rng() & 0xFFFF ) ) ); }
        v = sorted_unique( std::move( v ) );
        return set_difference_of( v, values );
    }() };

    {
        SCOPED_TRACE( "sorted add_many" );
        Bitmap bm;
        bm.add_many( values );
        ASSERT_TRUE( matches( bm, values ) );
        expect_contains_everything( bm, p, rng );
        {
            SCOPED_TRACE( "copy" );
            Bitmap const copy{ bm };
            expect_contains_everything( copy, p, rng );
        }
        {
            SCOPED_TRACE( "moved-to" );
            Bitmap moved{ std::move( bm ) };
            expect_contains_everything( moved, p, rng );
        }
    }
    {
        SCOPED_TRACE( "run-optimized" );
        Bitmap bm;
        bm.add_many( values );
        bm.optimize();
        ASSERT_TRUE( matches( bm, values ) );
        expect_contains_everything( bm, p, rng );
    }
    {
        SCOPED_TRACE( "added out of order, one by one" );
        auto shuffled{ values };
        std::ranges::shuffle( shuffled, rng );
        Bitmap bm;
        add_one_by_one( bm, std::span<key_type const>{ shuffled } );
        ASSERT_TRUE( matches( bm, values ) );
        expect_contains_everything( bm, p, rng );
        {
            SCOPED_TRACE( "copy" );
            Bitmap const copy{ bm };
            expect_contains_everything( copy, p, rng );
        }
        {
            SCOPED_TRACE( "move-assigned" );
            Bitmap moved;
            moved = std::move( bm );
            expect_contains_everything( moved, p, rng );
        }
    }
    {
        SCOPED_TRACE( "add_many in reverse batches" );
        Bitmap bm;
        auto const batch{ std::max<std::size_t>( 1, values.size() / 7 ) };
        for ( std::size_t end{ values.size() }; end > 0; ) {
            auto const begin{ end > batch ? end - batch : 0 };
            bm.add_many( std::span{ values.data() + begin, end - begin } );
            end = begin;
        }
        // EXPECT: the contains checks below are still meaningful when the content check fails.
        EXPECT_TRUE( matches( bm, values ) );
        expect_contains_everything( bm, p, rng );
    }
    {
        SCOPED_TRACE( "after remove" );
        Bitmap bm;
        bm.add_many( set_union_of( values, extra ) );
        bm.remove_many( extra );
        ASSERT_TRUE( matches( bm, values ) );
        expect_contains_everything( bm, p, rng );
        {
            SCOPED_TRACE( "copy" );
            Bitmap const copy{ bm };
            expect_contains_everything( copy, p, rng );
        }
    }
    {
        // Whole chunks emptied by remove: their members turn into misses.
        SCOPED_TRACE( "after emptying chunks" );
        Bitmap bm;
        bm.add_many( values );
        std::vector<key_type> doomed, kept;
        for ( auto const v : values ) { ( ( ( v / stride ) % 3 == 1 ) ? doomed : kept ).push_back( v ); }
        remove_one_by_one( bm, std::span<key_type const>{ doomed } );
        ASSERT_TRUE( matches( bm, kept ) );
        auto const after{ make_probes<key_type>( kept, stride, rng ) };
        expect_contains_everything( bm, after, rng );
        std::size_t wrong{ 0 };
        for ( auto const v : doomed ) { wrong += bm.contains( v ) ? 1 : 0; }
        EXPECT_EQ( wrong, 0U ) << "a removed member is still reported";
    }
}

template <typename Bitmap>
void contains_in_all_states_sweep( std::initializer_list<typename Bitmap::key_type> strides ) {
    for ( auto const stride : strides ) {
        for ( auto const k : { kinds::arrays, kinds::bitsets, kinds::runs, kinds::mixed } ) {
            // Around the limits of the lookup forms: 4 chunks (no last-key shortcut up to it), 16 (one vector), 64
            // (unprefetched search) and the 512 chunk lookup-index threshold.
            for ( std::size_t const chunks : { 1, 2, 3, 4, 5, 15, 16, 17, 40, 64, 65, 700 } ) {
                if ( static_cast<std::uint64_t>( stride ) == ( std::uint64_t{ 1 } << 40 ) && chunks > 40 && k != kinds::mixed ) { continue; }
                contains_in_all_states_case<Bitmap>( k, chunks, stride );
            }
        }
    }
}

TEST( ContainsStates, Bitmap32 ) {
    contains_in_all_states_sweep<bitmap<std::uint32_t>>( { 1U << 16 } );
}
TEST( ContainsStates, CowBitmap32 ) {
    contains_in_all_states_sweep<CowBitmap32>( { 1U << 16 } );
}
TEST( ContainsStates, LazyCowBitmap32 ) {
    contains_in_all_states_sweep<LazyCowBitmap32>( { 1U << 16 } );
}
TEST( ContainsStates, Bitmap64Adjacent ) {
    contains_in_all_states_sweep<bitmap<std::uint64_t>>( { std::uint64_t{ 1 } << 16 } );
}
TEST( ContainsStates, Bitmap64Wide ) {
    contains_in_all_states_sweep<bitmap<std::uint64_t>>( { std::uint64_t{ 1 } << 32, std::uint64_t{ 1 } << 40 } );
}

// Every key of a small domain, asked in ascending, descending and random order through one context that is never reset, over
// arrays and runs of every small length (the block search has 16-value blocks), at both ends of a chunk, beside an absent
// chunk and beside a held one (16-bit keys have one chunk, which is the whole domain). The reference is a table of flags.
template <typename Key>
void every_key_around_small_containers() {
    std::mt19937_64 rng{ 0xA45E };
    std::size_t constexpr chunk { sizeof( Key ) == 2 ? 0U : 65536U };       // where the chunk with the containers begins
    std::size_t constexpr domain{ sizeof( Key ) == 2 ? 65536U : 3 * 65536U };
    for ( std::size_t count{ 0 }; count <= 70; ++count ) {
        for ( bool const runs : { false, true } ) {
            std::vector<bool> held( domain );
            bitmap<Key> bm;
            for ( std::size_t i{ 0 }; i < count; ++i ) {
                auto const near_end{ rng() % 2 != 0 };
                auto const first { ( near_end ? chunk + 65535 - rng() % 200 : chunk + rng() % 200 ) };
                auto const length{ runs ? 1 + rng() % 6 : 1 };
                for ( auto v{ first }; v < first + length && v < held.size(); ++v ) {
                    if ( !held[ v ] ) { held[ v ] = true; EXPECT_TRUE( bm.add( static_cast<Key>( v ) ) ); }
                }
            }
            if ( runs ) { bm.optimize(); }
            std::vector<Key> keys;
            for ( auto const end : { chunk, chunk + 65536 } ) {
                for ( auto v{ end - std::min<std::size_t>( end, 300 ) }; v < std::min( end + 300, domain ); ++v ) { keys.push_back( static_cast<Key>( v ) ); }
            }
            typename bitmap<Key>::const_bulk_context ctx{};
            std::size_t wrong{ 0 };
            auto const ask{ [&] { for ( auto const v : keys ) { wrong += bm.contains_bulk( ctx, v ) == held[ v ] ? 0 : 1; } } };
            ask();
            std::ranges::reverse( keys );
            ask();
            std::ranges::shuffle( keys, rng );
            ask();
            EXPECT_EQ( wrong, 0U ) << count << ( runs ? " runs" : " values" );
        }
    }
}

TEST( ContainsStates, EveryKeyAroundSmallContainers ) {
    every_key_around_small_containers<std::uint16_t>();
    every_key_around_small_containers<std::uint32_t>();
    every_key_around_small_containers<std::uint64_t>();
}

// One context, never reset, over neighbouring chunks of every kind: what it keeps of one chunk (a range, the words of a
// bitset) does not answer for the next.
template <typename Key>
void every_key_over_neighbouring_kinds() {
    bitmap<Key> bm;
    std::vector<bool> held( 6 * 65536 );
    auto const hold{ [&]( std::size_t const v ) { held[ v ] = true; (void)bm.add( static_cast<Key>( v ) ); } };
    for ( std::size_t v{ 0 }; v < 60000; v += 3 ) { hold( 1 * 65536 + v ); }        // a bitset
    for ( std::size_t v{ 1000 }; v < 64000; v += 700 ) { hold( 2 * 65536 + v ); }   // an array
    for ( std::size_t v{ 0 }; v < 60000; v += 5 ) { hold( 3 * 65536 + v ); }        // a bitset
    for ( std::size_t v{ 1001 }; v < 9000; ++v ) { hold( 4 * 65536 + v ); }         // one run
    bm.optimize();
    ASSERT_EQ( bm.statistics().bitset_containers, 2U );
    ASSERT_EQ( bm.statistics().array_containers, 1U );
    ASSERT_EQ( bm.statistics().run_containers, 1U );

    std::vector<Key> keys( held.size() );
    for ( std::size_t v{ 0 }; v < keys.size(); ++v ) { keys[ v ] = static_cast<Key>( v ); }
    typename bitmap<Key>::const_bulk_context ctx{};
    std::size_t wrong{ 0 };
    auto const ask{ [&] { for ( auto const v : keys ) { wrong += bm.contains_bulk( ctx, v ) != held[ v ]; } } };
    ask();
    std::ranges::reverse( keys );
    ask();
    std::ranges::shuffle( keys, std::mt19937_64{ 0xB17 } );
    ask();
    EXPECT_EQ( wrong, 0U );
}

TEST( ContainsStates, EveryKeyOverNeighbouringKinds ) {
    every_key_over_neighbouring_kinds<std::uint32_t>();
    every_key_over_neighbouring_kinds<std::uint64_t>();
}

// Bitmaps of every small number of chunks, whose table is searched in a way that depends on its size: each chunk held is found and
// none beside it, whether the chunks are neighbours or lie apart.
template <typename Key>
void every_table_size() {
    for ( unsigned chunks{ 1 }; chunks <= 140; ++chunks ) {
        for ( unsigned const stride : { 1U, 3U, 400U } ) {
            bitmap<Key> bm;
            for ( unsigned c{ 0 }; c < chunks; ++c ) { EXPECT_TRUE( bm.add( static_cast<Key>( Key{ ( c + 1 ) * stride } * 65536 + 7 ) ) ); }
            std::size_t wrong{ 0 };
            for ( unsigned at{ 0 }; at <= ( chunks + 1 ) * stride + 1; at += stride > 3 && at % stride == 1 ? stride - 2 : 1 ) {
                auto const key { static_cast<Key>( Key{ at } * 65536 + 7 ) };
                auto const held{ at != 0 && at % stride == 0 && at / stride <= chunks };
                wrong += bm.contains( key ) != held;
                wrong += bm.contains( static_cast<Key>( key + 1 ) );
                wrong += bm.intersects( sorted_keys{ std::span{ &key, 1 } } ) != held;
            }
            EXPECT_EQ( wrong, 0U ) << chunks << " chunks, stride " << stride;
        }
    }
}

TEST( ContainsStates, EveryTableSize ) {
    every_table_size<std::uint32_t>();
    every_table_size<std::uint64_t>();
}

// A table of many entries (several leaves, and a directory over them, for 64-bit keys). The bitmap is moved and swapped
// while one context walks it.
template <typename Bitmap>
void walk_many_chunks_of_a_moving_bitmap( std::uint64_t const stride, unsigned const chunks ) {
    using key_type = typename Bitmap::key_type;
    auto bm{ std::make_unique<Bitmap>() };
    std::vector<key_type> keys;
    for ( unsigned c{ 0 }; c < chunks; ++c ) {
        for ( unsigned v{ 0 }; v < 3; ++v ) {
            auto const key{ static_cast<key_type>( c * stride * 65536U + 100 * v + 5 ) };
            (void)bm->add( key );
            keys.push_back( key );
        }
    }
    typename Bitmap::const_bulk_context ctx{};
    std::size_t wrong{ 0 };
    for ( std::size_t i{ 0 }; i < keys.size(); ++i ) {
        wrong += !bm->contains_bulk( ctx, keys[ i ] );
        if ( i % 97 == 0 ) { auto next{ std::make_unique<Bitmap>( std::move( *bm ) ) }; bm = std::move( next ); }
        if ( i % 101 == 0 ) {
            Bitmap other;
            (void)other.add( key_type{ 9 } );
            other.swap( *bm );
            auto next{ std::make_unique<Bitmap>() };
            *next = std::move( other );
            bm = std::move( next );
        }
        wrong += bm->contains_bulk( ctx, static_cast<key_type>( keys[ i ] + 1 ) );
        wrong += bm->contains_bulk( ctx, static_cast<key_type>( keys[ i ] - 1 ) );
        wrong += bm->contains_bulk( ctx, static_cast<key_type>( keys[ i ] + 40000 ) );
        wrong += bm->contains_bulk( ctx, static_cast<key_type>( keys[ i ] + 65536 ) ) != bm->contains( static_cast<key_type>( keys[ i ] + 65536 ) );
    }
    for ( std::size_t i{ keys.size() }; i-- != 0; ) {
        wrong += !bm->contains_bulk( ctx, keys[ i ] );
        wrong += bm->contains_bulk( ctx, static_cast<key_type>( keys[ i ] - 1 ) );
    }
    EXPECT_EQ( wrong, 0U ) << chunks << " chunks, stride " << stride;
}

TEST( ContainsStates, ManyChunksOfAMovingBitmap ) {
    using atomic_64 = bitmap<std::uint64_t, default_container_set<std::uint64_t>, cow_atomic_refcount>;
    walk_many_chunks_of_a_moving_bitmap<bitmap<std::uint32_t>>( 3, 5000 );
    walk_many_chunks_of_a_moving_bitmap<LazyCowBitmap32>( 1, 20000 );
    walk_many_chunks_of_a_moving_bitmap<bitmap<std::uint64_t>>( 1U << 20, 5000 );
    walk_many_chunks_of_a_moving_bitmap<atomic_64>( 1, 20000 );
    walk_many_chunks_of_a_moving_bitmap<atomic_64>( 3, 70000 );
}

// The whole domain is one range when the bitmap is empty or full.
TEST( ContainsStates, WholeDomainRange ) {
    std::uint32_t constexpr max{ 0xFFFFFFFF };
    bitmap<std::uint32_t> const empty;
    bitmap<std::uint32_t>::const_bulk_context ctx{};
    for ( auto const v : { 0U, max, 1U, max - 1, max, 0U } ) { EXPECT_FALSE( empty.contains_bulk( ctx, v ) ); }
    bitmap<std::uint16_t> all;
    all.add_closed_range( 0, 0xFFFF );
    bitmap<std::uint16_t>::const_bulk_context all_ctx{};
    for ( std::uint32_t v{ 0 }; v <= 0xFFFF; ++v ) { ASSERT_TRUE( all.contains_bulk( all_ctx, static_cast<std::uint16_t>( v ) ) ); }
}

// Every 16-bit key, in ascending, descending and random order and in steps, over each kind of container, with and without
// the two ends of the domain among the values.
template <typename Bitmap>
void every_16_bit_key() {
    std::mt19937_64 rng{ 0x16B17 };
    std::vector<std::uint16_t> ascending( 65536 );
    for ( std::size_t v{ 0 }; v < ascending.size(); ++v ) { ascending[ v ] = static_cast<std::uint16_t>( v ); }
    auto descending{ ascending };
    std::ranges::reverse( descending );
    auto random{ ascending };
    std::ranges::shuffle( random, rng );
    std::vector<std::uint16_t> steps;
    for ( std::uint32_t v{ 0 }; v < 40 * 65536; v += 31 ) { steps.push_back( static_cast<std::uint16_t>( v ) ); }   // begins anew forty times

    for ( auto const k : { kinds::arrays, kinds::bitsets, kinds::runs } ) {
        for ( bool const ends : { false, true } ) {
            for ( bool const optimized : { false, true } ) {
                SCOPED_TRACE( ::testing::Message() << name_of( k ) << ( ends ? ", with the ends" : "" ) << ( optimized ? ", optimized" : "" ) );
                std::vector<bool> held( 65536 );
                for ( auto const v : chunk_lows( k, 0, rng ) ) { held[ v ] = true; }
                held[ 0 ] = held[ 65535 ] = ends;
                Bitmap bm;
                for ( auto const v : ascending ) { if ( held[ v ] ) { EXPECT_TRUE( bm.add( v ) ); } }
                if ( optimized ) { bm.optimize(); }
                typename Bitmap::const_bulk_context through_all{};
                for ( auto const * const keys : { &ascending, &descending, &random, &steps } ) {
                    typename Bitmap::bulk_context       bulk{};
                    typename Bitmap::const_bulk_context fresh{};
                    std::size_t wrong{ 0 };
                    for ( auto const v : *keys ) {
                        wrong += bm.contains     ( v              ) != held[ v ];
                        wrong += bm.contains_bulk( bulk       , v ) != held[ v ];
                        wrong += bm.contains_bulk( fresh      , v ) != held[ v ];
                        wrong += bm.contains_bulk( through_all, v ) != held[ v ];
                    }
                    EXPECT_EQ( wrong, 0U );
                }
            }
        }
    }
}

TEST( ContainsStates, Every16BitKey ) {
    every_16_bit_key<bitmap<std::uint16_t>>();
    every_16_bit_key<bitmap<std::uint16_t, default_container_set<std::uint16_t>, cow_atomic_refcount, run_selection_lazy>>();
}

// ---- how long a const_bulk_context is valid ----

template <typename Bitmap>
class ConstBulkContext : public ::testing::Test {
public:
    using key_type = typename Bitmap::key_type;
    using context  = typename Bitmap::const_bulk_context;

    // Three chunks (one, for 16-bit keys): a few values, one long run, a bitset.
    static constexpr key_type chunk( unsigned const index ) { return static_cast<key_type>( sizeof( key_type ) == 2 ? 0U : index * 65536U ); }
    static Bitmap make( kinds const only = kinds::mixed ) {
        Bitmap bm;
        auto const wanted{ [ only ]( kinds const k ) { return only == k || ( only == kinds::mixed && sizeof( key_type ) != 2 ); } };
        if ( wanted( kinds::arrays ) || ( only == kinds::mixed && sizeof( key_type ) == 2 ) ) {
            for ( unsigned v{ 1000 }; v < 1400; v += 50 ) { EXPECT_TRUE( bm.add( static_cast<key_type>( chunk( 1 ) + v ) ) ); }
        }
        if ( wanted( kinds::runs ) ) { bm.add_closed_range( static_cast<key_type>( chunk( 2 ) + 1000 ), static_cast<key_type>( chunk( 2 ) + 5000 ) ); }
        if ( wanted( kinds::bitsets ) ) { for ( unsigned v{ 0 }; v < 60000; v += 3 ) { EXPECT_TRUE( bm.add( static_cast<key_type>( chunk( 3 ) + v ) ) ); } }
        return bm;
    }
    static Bitmap other() {
        Bitmap bm;
        for ( unsigned c{ 1 }; c < 5; ++c ) {
            for ( unsigned v{ 0 }; v < 3000; v += 7 ) { (void)bm.add( static_cast<key_type>( chunk( c ) + v ) ); }
        }
        return bm;
    }

    // Keys inside and outside every range of make(), ascending.
    static std::vector<key_type> keys() {
        std::vector<key_type> result;
        for ( unsigned c{ 0 }; c < 5; ++c ) {
            for ( unsigned const low : { 0U, 999U, 1000U, 1001U, 1049U, 1050U, 1350U, 4999U, 5000U, 5001U, 59997U, 65535U } ) { result.push_back( static_cast<key_type>( chunk( c ) + low ) ); }
        }
        std::ranges::sort( result );
        return result;
    }
};
using ConstBulkContextBitmaps = ::testing::Types<
    bitmap<std::uint16_t>, bitmap<std::uint32_t>, bitmap<std::uint64_t>, CowBitmap32, LazyCowBitmap32,
    bitmap<std::uint64_t, default_container_set<std::uint64_t>, cow_atomic_refcount>
>;
TYPED_TEST_SUITE( ConstBulkContext, ConstBulkContextBitmaps );

// A context goes with the keys when the bitmap is moved or swapped: the first call after it is answered from what the context
// holds, whatever that is.
TYPED_TEST( ConstBulkContext, StaysValidAcrossMoveAndSwap ) {
    using fixture = ConstBulkContext<TypeParam>;
    for ( auto const k : { kinds::arrays, kinds::runs, kinds::bitsets, kinds::mixed } ) {
        for ( auto const last : fixture::keys() ) {
            auto const reference{ fixture::make( k ) };
            auto const expect_same{ [&]( TypeParam const & bm, typename fixture::context ctx, char const * const what ) {
                std::size_t wrong{ bm.contains_bulk( ctx, last ) != reference.contains( last ) };
                for ( auto const v : fixture::keys() ) { wrong += bm.contains_bulk( ctx, v ) != reference.contains( v ); }
                EXPECT_EQ( wrong, 0U ) << what << ", " << name_of( k ) << ", after key " << static_cast<unsigned long long>( last );
            } };
            auto bm{ std::make_unique<TypeParam>( fixture::make( k ) ) };
            typename fixture::context ctx{};
            EXPECT_EQ( bm->contains_bulk( ctx, last ), reference.contains( last ) );
            auto moved{ std::make_unique<TypeParam>( std::move( *bm ) ) };
            bm.reset();   // where the bitmap was is freed memory from here on
            expect_same( *moved, ctx, "move construction" );
            TypeParam assigned{ fixture::other() };
            assigned = std::move( *moved );
            moved.reset();
            expect_same( assigned, ctx, "move assignment" );
            auto swapped{ fixture::other() };
            swapped.swap( assigned );
            expect_same( swapped, ctx, "swap" );
            std::swap( swapped, assigned );
            expect_same( assigned, ctx, "std::swap" );
        }
    }
}

// A program that declares the bitmap trivially relocatable moves it by copying its bytes, a payload kept inside a
// container handle included.
TYPED_TEST( ConstBulkContext, StaysValidWhenTheBytesOfTheBitmapAreMoved ) {
    using key_type = typename TestFixture::key_type;
    for ( unsigned const count : { 3U, 8U, 12U, 1000U } ) {
        alignas( TypeParam ) std::array<std::byte, sizeof( TypeParam )> from;
        alignas( TypeParam ) std::array<std::byte, sizeof( TypeParam )> to;
        auto * const source{ ::new ( from.data() ) TypeParam{} };
        for ( unsigned i{ 0 }; i < count; ++i ) { EXPECT_TRUE( source->add( static_cast<key_type>( 1000 + 10 * i ) ) ); }
        typename TestFixture::context after_a_hit{}, after_a_miss{};
        EXPECT_TRUE ( source->contains_bulk( after_a_hit , key_type{ 1010 } ) );
        EXPECT_FALSE( source->contains_bulk( after_a_miss, key_type{ 1011 } ) );
        std::memcpy( to.data(), from.data(), sizeof( TypeParam ) );
        from.fill( std::byte{ 0xEE } );   // the old object is gone, without its destructor
        auto * const moved{ std::launder( reinterpret_cast<TypeParam *>( to.data() ) ) };
        std::size_t wrong{ 0 };
        for ( unsigned v{ 0 }; v < 12000; ++v ) {
            auto const held{ v >= 1000 && v < 1000 + 10 * count && v % 10 == 0 };
            wrong += moved->contains_bulk( after_a_hit , static_cast<key_type>( v ) ) != held;
            wrong += moved->contains_bulk( after_a_miss, static_cast<key_type>( v ) ) != held;
        }
        EXPECT_EQ( wrong, 0U ) << count << " values";
        std::destroy_at( moved );
    }
}

// Reading the bitmap, copying it and changing the copy leave its contexts valid. The build that checks contexts ends the program
// where one of these calls counts as a change.
TYPED_TEST( ConstBulkContext, StaysValidAcrossReads ) {
    using fixture = ConstBulkContext<TypeParam>;
    using key_type = typename fixture::key_type;
    auto bm{ fixture::make() };        // not const: the calls below must not pick a member that writes
    auto const reference{ fixture::make() };
    auto const o{ fixture::other() };
    typename fixture::context ctx{};
    auto const keys{ fixture::keys() };
    std::size_t next{ 0 };
    auto const still_valid{ [&]( char const * const what ) {
        for ( unsigned i{ 0 }; i < 3; ++i ) {
            auto const v{ keys[ next++ % keys.size() ] };
            EXPECT_EQ( bm.contains_bulk( ctx, v ), reference.contains( v ) ) << what;
        }
    } };
    still_valid( "nothing" );
    std::size_t sum{ 0 };
    auto const read{ [&]( char const * const what, auto const & call ) { sum += static_cast<std::size_t>( call() ); still_valid( what ); } };
    TypeParam scratch;
    typename TypeParam::bulk_context bulk{};
    auto const range{ key_range::half_open( 5, 5000 ) };
    std::array<TypeParam const *, 2> const operands{ &bm, &o };
    for ( unsigned round{ 0 }; round < 8; ++round ) {
        read( "size"           , [&] { return bm.size() + bm.byte_size() + bm.data_byte_size() + bm.container_count() + bm.statistics().run_containers; } );
        read( "validate"       , [&] { return bm.validate() == nullptr; } );
        read( "front, back"    , [&] { return bm.front() + bm.back(); } );
        read( "contains"       , [&] { return bm.contains( 1000 ) + bm.contains_bulk( bulk, 1000 ); } );
        read( "iteration"      , [&] { std::size_t n{ 0 }; for ( auto const v : bm ) { n += v; } bm.for_each( [&]( auto const v ) { n += v; } ); return n; } );
        read( "to_array"       , [&] { return bm.to_array().size(); } );
        read( "intersects"     , [&] { return bm.intersects( o ) + o.intersects( bm ) + bm.intersects( range ); } );
        read( "cardinality"    , [&] { return bm.and_cardinality( o ) + bm.xor_cardinality( o ) + bm.or_cardinality( o ) + bm.cardinality_in_range( 5, 5000 ); } );
        read( "subset, equal"  , [&] { return bm.is_subset_of( o ) + bm.is_superset_of( o ) + ( bm == o ) + ( bm == reference ); } );
        read( "operators, left", [&] { return ( bm | o ).size() + ( bm & o ).size() + ( bm - o ).size() + ( bm ^ o ).size(); } );
        read( "operators, right", [&] { return ( o | bm ).size() + ( o & bm ).size() + ( o - bm ).size() + ( o ^ bm ).size(); } );
        read( "intersect_into" , [&] { bm.intersect_into ( o, scratch ); return scratch.size(); } );
        read( "union_into"     , [&] { bm.union_into     ( o, scratch ); return scratch.size(); } );
        read( "difference_into", [&] { bm.difference_into( o, scratch ); return scratch.size(); } );
        read( "keeping runs"   , [&] { bm.difference_into_keeping_runs( o, scratch ); return scratch.size(); } );
        read( "xor_into"       , [&] { bm.xor_into       ( o, scratch ); return scratch.size(); } );
        read( "of many"        , [&] { return TypeParam::and_many( operands ).size() + TypeParam::xor_many( operands ).size(); } );
        read( "a view"         , [&] { return ( view_of( bm ) & view_of( o ) ).size(); } );
        read( "as an operand"  , [&] { auto c{ o }; c |= bm; c &= bm; c ^= bm; c -= bm; c |= bm; return c.size(); } );
        read( "a copy, changed", [&] {
            auto copy{ bm };
            (void)copy.add( static_cast<key_type>( fixture::chunk( 1 ) + 1001 ) );
            (void)copy.remove( static_cast<key_type>( fixture::chunk( 3 ) + 3 ) );
            copy.optimize();
            return copy.size();
        } );
        read( "a copy, dropped", [&] { auto copy{ std::make_unique<TypeParam>( bm ) }; return copy->size(); } );
    }
    EXPECT_NE( sum, 0U );
}

#if FRSR_ROARING_CHECK_BULK_CONTEXTS
#ifdef NDEBUG
constexpr char const * misuse_message{ "" };   // the program ends without one
#else
constexpr char const * misuse_message{ "a const_bulk_context was used after" };
#endif

// The context is checked at the first call after each member that can change the bitmap, and the change is in another chunk than
// the one the context holds wherever the keys are wide enough for that.
TYPED_TEST( ConstBulkContext, UseAfterAChangeEndsTheProgram ) {
    using fixture  = ConstBulkContext<TypeParam>;
    using key_type = typename fixture::key_type;
    using change   = std::pair<char const *, void ( * )( TypeParam &, TypeParam const & )>;
    static constexpr auto at{ []( unsigned const c, unsigned const low ) { return static_cast<key_type>( fixture::chunk( c ) + low ); } };
    static std::array<key_type, 3> const some{ at( 3, 1 ), at( 3, 3 ), at( 3, 40001 ) };
    static constexpr auto range{ []( unsigned const c, unsigned const from, unsigned const to ) { return key_range::closed( at( c, from ), at( c, to ) ); } };
    static constexpr change changes[]{
        { "add"                     , []( auto & bm, auto const &   ) { (void)bm.add   ( at( 3, 1 ) ); } },
        { "add, in an array"        , []( auto & bm, auto const &   ) { (void)bm.add   ( at( 1, 1500 ) ); } },
#if !FRSR_ROARING_TEST_SHARE_EVERY_TABLE
        // A call that finds nothing to change leaves a shared table alone, and the context stays valid.
        { "add, held already"       , []( auto & bm, auto const &   ) { (void)bm.add   ( at( 1, 1000 ) ); } },
#endif
        { "remove"                  , []( auto & bm, auto const &   ) { (void)bm.remove( at( 1, 1350 ) ); } },
        { "add_bulk, array"         , []( auto & bm, auto const &   ) { typename TypeParam::bulk_context c{}; (void)bm.add_bulk( c, at( 1, 1500 ) ); } },
        { "add_closed_range"        , []( auto & bm, auto const &   ) { bm.add_closed_range   ( at( 3, 100 ), at( 3, 200 ) ); } },
        { "remove_closed_range"     , []( auto & bm, auto const &   ) { bm.remove_closed_range( at( 1, 1300 ), at( 1, 1390 ) ); } },
        { "flip_closed_range"       , []( auto & bm, auto const &   ) { bm.flip_closed_range  ( at( 3, 100 ), at( 3, 200 ) ); } },
        { "add_many"                , []( auto & bm, auto const &   ) { bm.add_many   ( some ); } },
        { "remove_many"             , []( auto & bm, auto const &   ) { bm.remove_many( std::array<key_type, 2>{ at( 1, 1000 ), at( 1, 1350 ) } ); } },
        { "add_many_unsorted"       , []( auto & bm, auto const &   ) { bm.add_many_unsorted( std::array<key_type, 2>{ at( 3, 40001 ), at( 1, 1 ) } ); } },
        { "remove_many_unsorted"    , []( auto & bm, auto const &   ) { bm.remove_many_unsorted( std::array<key_type, 2>{ at( 1, 1350 ), at( 1, 1000 ) } ); } },
        { "|="                      , []( auto & bm, auto const & o ) { bm |= o; } },
        { "&="                      , []( auto & bm, auto const & o ) { bm &= o; } },
        { "-="                      , []( auto & bm, auto const & o ) { bm -= o; } },
        { "^="                      , []( auto & bm, auto const & o ) { bm ^= o; } },
        { "subtract_keeping_runs"   , []( auto & bm, auto const & o ) { bm.subtract_keeping_runs( o ); } },
        { "|= a view"               , []( auto & bm, auto const & o ) { bm |= view_of( o ); } },
        { "&= a view"               , []( auto & bm, auto const & o ) { bm &= view_of( o ); } },
        { "-= a view"               , []( auto & bm, auto const & o ) { bm -= view_of( o ); } },
        { "^= a view"               , []( auto & bm, auto const & o ) { bm ^= view_of( o ); } },
        { "or_with a range"         , []( auto & bm, auto const &   ) { bm.or_with    ( range( 3, 100, 200 ) ); } },
        { "and_with a range"        , []( auto & bm, auto const &   ) { bm.and_with   ( range( 1, 1000, 1100 ) ); } },
        { "andnot_with a range"     , []( auto & bm, auto const &   ) { bm.andnot_with( range( 1, 1000, 1100 ) ); } },
        { "xor_with a range"        , []( auto & bm, auto const &   ) { bm.xor_with   ( range( 1, 1000, 1100 ) ); } },
        { "or_with keys"            , []( auto & bm, auto const &   ) { bm.or_with    ( std::span<key_type const>{ some } ); } },
        { "and_with keys"           , []( auto & bm, auto const &   ) { bm.and_with   ( std::span<key_type const>{ some } ); } },
        { "a lazy union"            , []( auto & bm, auto const & o ) { bm.bulk_or_intermediate( o ); bm.bulk_or_finish(); } },
        { "a lazy union, bitsets"   , []( auto & bm, auto const & o ) { bm.bulk_or_intermediate( o ); bm.bulk_or_finish_keep_bitsets(); } },
        { "a lazy xor"              , []( auto & bm, auto const & o ) { bm.bulk_xor_intermediate( o ); bm.bulk_xor_repair_after_lazy(); } },
        { "or_many_in_place"        , []( auto & bm, auto const & o ) { std::array<TypeParam const *, 2> const a{ &o, &o }; bm.or_many_in_place( a ); } },
        { "or_many_sorted_in_place" , []( auto & bm, auto const & o ) { std::array<TypeParam const *, 2> a{ &o, &o }; bm.or_many_sorted_in_place( a ); } },
        { "or_many_heap_in_place"   , []( auto & bm, auto const & o ) { std::array<TypeParam const *, 2> a{ &o, &o }; bm.or_many_heap_in_place( a ); } },
        { "xor_many_in_place"       , []( auto & bm, auto const & o ) { std::array<TypeParam const *, 1> const a{ &o }; bm.xor_many_in_place( a ); } },
        { "and_many_sorted_in_place", []( auto & bm, auto const & o ) { std::array<TypeParam const *, 2> a{ &o, &o }; bm.and_many_sorted_in_place( a ); } },
        { "the output of a union"   , []( auto & bm, auto const & o ) { o.union_into( o, bm ); } },
        { "of an intersection"      , []( auto & bm, auto const & o ) { o.intersect_into( o, bm ); } },
        { "of a difference"         , []( auto & bm, auto const & o ) { auto const p{ fixture::make() }; p.difference_into( o, bm ); } },
        { "of an xor"               , []( auto & bm, auto const & o ) { auto const p{ fixture::make() }; p.xor_into( o, bm ); } },
        { "of and_many_into"        , []( auto & bm, auto const & o ) { std::array<TypeParam const *, 2> const a{ &o, &o }; TypeParam::and_many_into( a, bm ); } },
        { "clear"                   , []( auto & bm, auto const &   ) { bm.clear(); } },
        { "clear_keep_capacity"     , []( auto & bm, auto const &   ) { bm.clear_keep_capacity(); } },
        { "in place"                , []( auto & bm, auto const &   ) { bm.clear_keep_capacity_in_place(); } },
        { "assignment"              , []( auto & bm, auto const & o ) { bm = o; } },
        { "move assignment"         , []( auto & bm, auto const & o ) { auto c{ o }; bm = std::move( c ); } },
        { "swap"                    , []( auto & bm, auto const & o ) { auto c{ o }; bm.swap( c ); } },
        { "moved from"              , []( auto & bm, auto const &   ) { auto const gone{ std::move( bm ) }; } },
        { "optimize"                , []( auto & bm, auto const &   ) { bm.optimize(); } },
        { "optimize_keep_bitsets"   , []( auto & bm, auto const &   ) { bm.optimize_keep_bitsets(); } },
        { "optimize_run_shaped"     , []( auto & bm, auto const &   ) { bm.optimize_run_shaped( 2 ); } },
        { "optimize_for_speed"      , []( auto & bm, auto const &   ) { bm.optimize_for_speed( 2 ); } },
        { "promote_large_arrays"    , []( auto & bm, auto const &   ) { bm.promote_large_arrays( 2 ); } },
        { "shrink_to_fit"           , []( auto & bm, auto const &   ) { (void)bm.shrink_to_fit(); } },
    };
    auto const o{ fixture::other() };
    auto const key{ at( 1, 1025 ) };   // between two values of the array
    // Consecutive values added one by one stay in an array, so that optimize() and its kin have a container to re-encode.
    auto const make{ [] {
        auto bm{ fixture::make() };
        for ( unsigned low{ 2000 }; low < 2300; ++low ) { EXPECT_TRUE( bm.add( at( 1, low ) ) ); }
        return bm;
    } };
    {
        auto optimized{ make() };
        auto const runs_before{ optimized.statistics().run_containers };
        optimized.optimize();
        ASSERT_GT( optimized.statistics().run_containers, runs_before );
    }
    for ( auto const & [ what, apply ] : changes ) {
        auto bm{ make() };
        typename fixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        apply( bm, o );
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message ) << what;
    }
}

// Operands of other kinds, and a frozen image borrowed into the bitmap.
TYPED_TEST( ConstBulkContext, UseAfterAWriteWithAnotherKindOfOperandEndsTheProgram ) {
    using key_type = typename TestFixture::key_type;
    auto const make{ [] {
        TypeParam bm;
        for ( unsigned i{ 0 }; i < 20; ++i ) { EXPECT_TRUE( bm.add( static_cast<key_type>( 1000 + 50 * i ) ) ); }
        return bm;
    } };
    auto const after{ [&]( char const * const what, auto const & change ) {
        auto bm{ make() };
        typename TestFixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key_type{ 1025 } ) );
        change( bm );
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key_type{ 1025 } ), misuse_message ) << what;
    } };
    std::bitset<4096> bits;
    bits.set( 1000 ).set( 1025 ).set( 2000 );
    std::array<std::uint64_t, 64> words{};
    words[ 16 ] = 2;   // the key 1025
    std::vector<key_type> const unsorted{ 1025, 3, 2000 };
    after( "or bitset"    , [&]( auto & bm ) { bm.or_with    ( bits ); } );
    after( "and bitset"   , [&]( auto & bm ) { bm.and_with   ( bits ); } );
    after( "andnot bitset", [&]( auto & bm ) { bm.andnot_with( bits ); } );
    after( "xor bitset"   , [&]( auto & bm ) { bm.xor_with   ( bits ); } );
    after( "or words"     , [&]( auto & bm ) { bm.or_with    ( bit_words{ std::span<std::uint64_t const>{ words } } ); } );
    after( "or unsorted"  , [&]( auto & bm ) { bm.or_with    ( unsorted ); } );
    after( "xor unsorted" , [&]( auto & bm ) { bm.xor_with   ( unsorted ); } );
    after( "assigned one built from keys", [&]( auto & bm ) { bm = TypeParam( unsorted ); } );
    after( "borrow_into"  , [&]( auto & bm ) {
        TypeParam source;
        for ( auto const v : unsorted ) { (void)source.add( v ); }
        static typename TypeParam::serialized_byte_vector image;
        source.serialize_frozen_to_vm_vector( image );
        auto const view{ TypeParam::frozen_view_from_vm_vector( image ) };
        ASSERT_TRUE( static_cast<bool>( view ) );
        view.borrow_into( bm );
    } );
}

// A chunk that enters or leaves the table moves the handles of the others.
TYPED_TEST( ConstBulkContext, UseAfterAChunkComesOrGoesEndsTheProgram ) {
    using key_type = typename TestFixture::key_type;
    if constexpr ( sizeof( key_type ) > 2 ) {
        auto const make{ [] {
            TypeParam bm;
            for ( unsigned c{ 2 }; c < 12; c += 2 ) { (void)bm.add( static_cast<key_type>( c * 65536 + 5 ) ); }
            for ( unsigned v{ 0 }; v < 60000; v += 3 ) { (void)bm.add( static_cast<key_type>( 14 * 65536 + v ) ); }
            return bm;
        } };
        auto const after{ [&]( char const * const what, auto const & change ) {
            // held, between two keys of a chunk, in an absent chunk, in the bitset, past the last chunk
            // (without the kept range a context holds nothing after a key that no chunk has)
            for ( key_type const key : {
                key_type{ 4 * 65536 + 5 }, key_type{ 4 * 65536 + 6 },
#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
                key_type{ 3 * 65536 },
#endif
                key_type{ 14 * 65536 + 3 }
#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
                , key_type{ 20 * 65536 }
#endif
            } ) {
                auto bm{ make() };
                typename TestFixture::context ctx{};
                (void)bm.contains_bulk( ctx, key );
                change( bm );
                EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message ) << what << ", key " << static_cast<unsigned long long>( key );
            }
        } };
        after( "a chunk in front", []( auto & bm ) { (void)bm.add( key_type{ 9 } ); } );
        after( "a chunk between" , []( auto & bm ) { (void)bm.add( key_type{ 7 * 65536 } ); } );
        after( "a chunk behind"  , []( auto & bm ) { (void)bm.add( key_type{ 30 * 65536 } ); } );
        after( "a chunk removed" , []( auto & bm ) { (void)bm.remove( key_type{ 2 * 65536 + 5 } ); } );
        after( "a bulk_context adds a chunk", []( auto & bm ) { typename TypeParam::bulk_context writer{}; (void)bm.add_bulk( writer, key_type{ 30 * 65536 } ); } );
    }
}

#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
// A context first used on a bitmap that holds nothing, then on the same bitmap or another one that holds keys.
TYPED_TEST( ConstBulkContext, UseOfAContextOfAnEmptyBitmapOnAFilledOneEndsTheProgram ) {
    using key_type = typename TestFixture::key_type;
    key_type constexpr key{ 7 };
    auto const filled{ [] { TypeParam bm; (void)bm.add( key_type{ 7 } ); return bm; } };
    {
        TypeParam bm;
        typename TestFixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        (void)bm.add( key );
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message ) << "added to";
    }
    {
        TypeParam bm;
        typename TestFixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        auto const other{ filled() };
        EXPECT_DEATH( (void)other.contains_bulk( ctx, key ), misuse_message ) << "another bitmap";
        bm = other;
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message ) << "copy assigned";
    }
    {
        TypeParam bm;
        typename TestFixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        bm = filled();
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message ) << "move assigned";
    }
    {
        auto source{ filled() };
        auto const target{ std::move( source ) };
        typename TestFixture::context ctx{};
        EXPECT_FALSE( source.contains_bulk( ctx, key ) );
        (void)source.add( key );
        EXPECT_DEATH( (void)source.contains_bulk( ctx, key ), misuse_message ) << "moved from, then added to";
    }
    {
        auto bm{ filled() };
        bm.clear();
        typename TestFixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        (void)bm.add( key );
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message ) << "cleared, then added to";
    }
}
#endif

// A bitmap that was moved from holds other keys: its context went with them.
TYPED_TEST( ConstBulkContext, UseOnTheSourceOfAMoveEndsTheProgram ) {
    using fixture = ConstBulkContext<TypeParam>;
    auto const key{ static_cast<typename fixture::key_type>( fixture::chunk( 1 ) + 1025 ) };
    {
        auto source{ fixture::make() };
        typename fixture::context ctx{};
        EXPECT_FALSE( source.contains_bulk( ctx, key ) );
        auto const target{ std::move( source ) };
        EXPECT_DEATH( (void)source.contains_bulk( ctx, key ), misuse_message ) << "move construction";
    }
    {
        auto source{ fixture::make() };
        auto target{ fixture::other() };
        typename fixture::context ctx{};
        EXPECT_FALSE( source.contains_bulk( ctx, key ) );
        target = std::move( source );
        EXPECT_DEATH( (void)source.contains_bulk( ctx, key ), misuse_message ) << "move assignment";
    }
}

// A table of more chunks than a copy takes by value is shared between a bitmap and its copy where table sharing is on. A
// write then gives the written bitmap a table of its own: its contexts are stale, those of the other holder are not.
TYPED_TEST( ConstBulkContext, OnASharedTableUseAfterAWriteEndsTheProgramOnlyForTheWrittenBitmap ) {
    using fixture  = ConstBulkContext<TypeParam>;
    using key_type = typename fixture::key_type;
    if constexpr ( sizeof( key_type ) > 2 ) {   // 16-bit keys have one chunk
        unsigned constexpr chunks{ 12 };
        auto const at{ []( unsigned const c, unsigned const low ) { return static_cast<key_type>( fixture::chunk( c ) + low ); } };
        TypeParam bm;
        typename TypeParam::touched_chunks touched;
        std::vector<key_type> values;
        for ( unsigned c{ 0 }; c < chunks; ++c ) {
            for ( unsigned low{ 2000 }; low < 2100; ++low ) { values.push_back( at( c, low ) ); EXPECT_TRUE( bm.add( values.back() ) ); }
        }
        touched.add_values( values );
        auto const key{ at( 5, 1025 ) };
        TypeParam part;   // some keys of one chunk, and of one the bitmap does not have
        for ( unsigned low{ 2000 }; low < 2050; ++low ) { (void)part.add( at( 7, low ) ); (void)part.add( at( chunks + 3, low ) ); }
        using change = void ( * )( TypeParam &, typename TypeParam::touched_chunks const &, TypeParam const & );
        static constexpr std::array<std::pair<char const *, change>, 8> changes{ {
            { "add"                , []( TypeParam & b, auto const &  , auto const &   ) { (void)b.add( static_cast<key_type>( fixture::chunk( 7 ) + 1 ) ); } },
            { "remove"             , []( TypeParam & b, auto const &  , auto const &   ) { (void)b.remove( static_cast<key_type>( fixture::chunk( 7 ) + 2000 ) ); } },
            { "add_closed_range"   , []( TypeParam & b, auto const &  , auto const &   ) { b.add_closed_range( static_cast<key_type>( fixture::chunk( 7 ) ), static_cast<key_type>( fixture::chunk( 7 ) + 9 ) ); } },
            { "optimize_run_shaped", []( TypeParam & b, auto const & t, auto const &   ) { std::as_const( b ).optimize_run_shaped( 2, t ); } },
            { "|="                 , []( TypeParam & b, auto const &  , auto const & p ) { b |= p; } },
            { "&="                 , []( TypeParam & b, auto const &  , auto const & p ) { b &= p; } },
            { "-="                 , []( TypeParam & b, auto const &  , auto const & p ) { b -= p; } },
            { "^="                 , []( TypeParam & b, auto const &  , auto const & p ) { b ^= p; } },
        } };
        for ( auto const & [ what, apply ] : changes ) {
            auto written{ bm };
            auto const holder{ written };
            typename fixture::context of_written{}, of_holder{};
            EXPECT_FALSE( std::as_const( written ).contains_bulk( of_written, key ) );
            EXPECT_FALSE( holder.contains_bulk( of_holder, key ) );
            apply( written, touched, part );
            EXPECT_DEATH( (void)std::as_const( written ).contains_bulk( of_written, key ), misuse_message ) << what;
            std::size_t wrong{ 0 };
            for ( auto const v : values ) { wrong += !holder.contains_bulk( of_holder, v ); }
            EXPECT_EQ( wrong, 0U ) << what;
        }
    }
}

// The changes that reach a container by another way than the chunk table.
TYPED_TEST( ConstBulkContext, UseAfterAChangeThroughAContextOrAConstCallEndsTheProgram ) {
    using fixture  = ConstBulkContext<TypeParam>;
    using key_type = typename fixture::key_type;
    auto const key{ static_cast<key_type>( fixture::chunk( 1 ) + 1025 ) };
    {
        auto bm{ fixture::make() };
        typename TypeParam::bulk_context writer{};
        EXPECT_TRUE( bm.add_bulk( writer, static_cast<key_type>( fixture::chunk( 1 ) + 1500 ) ) );
        typename fixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        EXPECT_TRUE( bm.add_bulk( writer, static_cast<key_type>( fixture::chunk( 1 ) + 1501 ) ) );   // the chunk the writer holds
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message );
    }
    {
        TypeParam bm;
        std::vector<key_type> values;
        for ( unsigned v{ 0 }; v < 1000; ++v ) { values.push_back( static_cast<key_type>( fixture::chunk( 1 ) + v ) ); }
        std::ranges::shuffle( values, std::mt19937_64{ 7 } );
        for ( auto const v : values ) { EXPECT_TRUE( bm.add( v ) ); }
        std::ranges::sort( values );
        ASSERT_EQ( bm.statistics().array_containers, 1U );
        typename fixture::context ctx{};
        EXPECT_FALSE( bm.contains_bulk( ctx, key ) );
        typename TypeParam::touched_chunks touched;
        touched.add_values( values );
        std::as_const( bm ).optimize_run_shaped( 2, touched );
        ASSERT_EQ( bm.statistics().run_containers, 1U );
        EXPECT_DEATH( (void)bm.contains_bulk( ctx, key ), misuse_message );
    }
}

// What the first call leaves in the context depends on where its key is. A change, and a use on a copy, are noticed from
// each of these states. (Without the kept range a context holds nothing after a key that no chunk has.)
TYPED_TEST( ConstBulkContext, UseAfterAChangeOrOnACopyEndsTheProgramWhateverTheContextHolds ) {
    using fixture  = ConstBulkContext<TypeParam>;
    using key_type = typename fixture::key_type;
    auto const at{ []( unsigned const c, unsigned const low ) { return static_cast<key_type>( fixture::chunk( c ) + low ); } };
    struct state {
        char const * what;
        TypeParam    bm;
        key_type     key;
    };
    std::vector<state> states;
    states.push_back( { "between two values of an array", fixture::make(), at( 1, 1025 ) } );
    states.push_back( { "in a bitset", fixture::make( kinds::bitsets ), at( 3, 1 ) } );
#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
    if constexpr ( sizeof( key_type ) != 2 ) {
        states.push_back( { "in an absent chunk", fixture::make(), at( 4, 7 ) } );
    }
    states.push_back( { "on an empty bitmap", TypeParam{}, at( 1, 1025 ) } );
#endif
    for ( auto & [ what, bm, key ] : states ) {
        typename fixture::context ctx{};
        EXPECT_FALSE( std::as_const( bm ).contains_bulk( ctx, key ) ) << what;
        {   // of the bitmap itself, or of a filled one in place of the empty one
            auto const filled{ bm.empty() ? fixture::make() : bm };
            auto const copy{ filled };
            EXPECT_DEATH( { auto stale{ ctx }; (void)copy.contains_bulk( stale, key ); }, misuse_message ) << what;
        }
        EXPECT_TRUE( bm.add( at( 1, 1501 ) ) ) << what;
        EXPECT_DEATH( (void)std::as_const( bm ).contains_bulk( ctx, key ), misuse_message ) << what;
        ctx = {};
        EXPECT_FALSE( std::as_const( bm ).contains_bulk( ctx, key ) ) << what;
        bm = fixture::other();
        EXPECT_DEATH( (void)std::as_const( bm ).contains_bulk( ctx, key ), misuse_message ) << what << ", assigned";
    }
}
#endif

} // namespace
